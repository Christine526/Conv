import torch
import numpy as np
import cv2
from tqdm import tqdm
from logger import Logger
from option import get_option
from data import import_loader
from loss import import_loss
from model import import_model
import multiprocessing as mp
import random
import os
from model.FDConv import WConv2dPlus
from thop import profile
os.environ['CUDA_VISIBLE_DEVICES'] = '8'


import time
import copy



@torch.no_grad()
def estimate_macs_g(net, sample_shape, device):
    """
    估算推理图的 GMACs / GFLOPs。
    为了避免把 WConv2dPlus 的训练期分支(FFT/卷积在权重上)算进去，这里对一个复制的模型做融合后再统计。
    需要安装 thop: pip install thop
    """
    net_copy = copy.deepcopy(net).eval().to(device)
    # 尝试把 WConv2dPlus 全部融合为单卷积
    for m in net_copy.modules():
        if isinstance(m, WConv2dPlus):
            if getattr(m, 'weight_fused', None) is None:
                try:
                    m.fuse_reparam_()
                except Exception:
                    pass

    dummy = torch.zeros(sample_shape, device=device)
    macs, params = profile(net_copy, inputs=(dummy,), verbose=False)
    gmacs = macs / 1e9
    gflops = gmacs * 2  # 若你论文习惯 1 MAC = 2 FLOPs，则这样换算；否则就报 GMACs 即可
    return gmacs, gflops

@torch.no_grad()
def benchmark_infer_time_ms(net, loader, device, warmup=5, iters=50, per_image=True):
    """
    返回推理时间（毫秒）。per_image=True 时为“每张图平均毫秒数”。
    仅统计模型前向（不含度量/保存），剔除 warmup。
    """
    net.eval()
    times = []
    it = 0
    for batch in loader:
        x = batch[0].to(device, non_blocking=True)
        B = x.size(0)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.time()
        _ = net(x)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        dt = time.time() - t0  # 秒
        if it >= warmup:
            ms = dt * 1000.0
            times.append(ms / B if per_image else ms)
        it += 1
        if it >= warmup + iters:
            break
    return float(np.mean(times)) if times else None


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train(opt, logger):
    logger.info('task: {}, model task: {}'.format(opt.task, opt.model_task))

    train_loader, valid_loader = import_loader(opt)
    lr = float(opt.config['train']['lr'])
    lr_warmup = float(opt.config['train']['lr_warmup'])

    loss_warmup = import_loss('warmup')
    loss_training = import_loss(opt.model_task)
    net = import_model(opt)
    # logger.info(net)
    num_params = count_parameters(net)
    logger.info("Total number of parameters: ", num_params)

    net.train()
    # Phase Warming-up
    if opt.config['train']['warmup']:
        logger.info('start warming-up')

        optim_warm = torch.optim.Adam(net.parameters(), lr_warmup, weight_decay=0)
        epochs = opt.config['train']['warmup_epoch']
        for epo in range(epochs):
            loss_li = []
            for img_inp, img_gt, _ in tqdm(train_loader, ncols=80):
                optim_warm.zero_grad()
                warmup_out1, warmup_out2 = net.forward_warm(img_inp)
                loss = loss_warmup(img_inp, img_gt, warmup_out1, warmup_out2)
                loss.backward()
                optim_warm.step()
                loss_li.append(loss.item())

            logger.info('epoch: {}, train_loss: {}'.format(epo+1, sum(loss_li)/len(loss_li)))
            torch.save(net.state_dict(), r'{}/model_pre.pkl'.format(opt.save_model_dir))
        logger.info('warming-up phase done')

    # Phase Training
    best_psnr = 0
    epochs = int(opt.config['train']['epoch'])
    optim = torch.optim.Adam(net.parameters(), lr, weight_decay=0)
    lr_sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optim, 50, 2, 1e-7)

    logger.info('start training')
    for epo in range(epochs):
        loss_li = []
        test_psnr = []
        net.train()
        for img_inp, img_gt, _ in tqdm(train_loader, ncols=80):
            out = net(img_inp)
            loss = loss_training(out, img_gt)
            optim.zero_grad()
            loss.backward()
            optim.step()
            loss_li.append(loss.item())
        lr_sch.step()

        # Validation
        net.eval()
        for img_inp, img_gt, _ in tqdm(valid_loader, ncols=80):
            with torch.no_grad():
                out = net(img_inp)
                mse = ((out - img_gt)**2).mean((2, 3))
                psnr = (1 / mse).log10().mean() * 10
            test_psnr.append(psnr.item())
        mean_psnr = sum(test_psnr)/len(test_psnr)

        if (epo+1) % int(opt.config['train']['save_every']) == 0:
            torch.save(net.state_dict(), r'{}/model_{}.pkl'.format(opt.save_model_dir, epo+1))

        logger.info('epoch: {}, training loss: {}, validation psnr: {}'.format(
            epo+1, sum(loss_li) / len(loss_li), sum(test_psnr) / len(test_psnr)
        ))

        if mean_psnr > best_psnr:
            best_psnr = mean_psnr
            torch.save(net.state_dict(), r'{}/model_best.pkl'.format(opt.save_model_dir))
            if opt.config['train']['save_slim']:
                net_slim = net.slim().to(opt.device)
                torch.save(net_slim.state_dict(), r'{}/model_best_slim.pkl'.format(opt.save_model_dir))
                logger.info('best model saved and re-parameterized in epoch {}'.format(epo+1))
            else:
                logger.info('best model saved in epoch in epoch {}'.format(epo+1))

    logger.info('training done')


def test(opt, logger):
    test_loader = import_loader(opt)
    net = import_model(opt)
    net.eval()

    # 取第一批仅用于 shape，不丢数据
    it = iter(test_loader)
    first_batch = next(it)
    first_inp, first_gt, first_name = first_batch
    C, H, W = first_inp.size(1), first_inp.size(2), first_inp.size(3)

    params_k = count_parameters(net) / 1e3
    # 平均推理时间（仅前向）
    time_ms  = benchmark_infer_time_ms(net, test_loader, opt.device, warmup=5, iters=50, per_image=True)
   
   # FLOPs(GMACs/GFLOPs)：对模型副本 fuse 后、固定 B=1 统计
    gmacs, gflops = estimate_macs_g(net, (1, C, H, W), opt.device)

    logger.info(f"[test] Param(K)={params_k:.3f}, GMACs={gmacs:.3f}, GFLOPs={gflops:.3f}, "
                f"avg_infer_time={time_ms:.4f}ms")
    
    psnr_list = []
    logger.info('start testing')


    # 先评估第一批，避免“偷吃”
    with torch.no_grad():
        out = net(first_inp.to(opt.device))
        mse = ((out - first_gt.to(opt.device))**2).mean((2, 3))
        psnr = (1 / mse).log10().mean() * 10
    psnr_list.append(psnr.item())
    logger.info('image name: {}, test psnr: {:.3f}'.format(first_name[0], psnr.item()))
    if opt.config['test']['save']:
        out_img = (out.clip(0, 1)[0] * 255).permute([1, 2, 0]).detach().cpu().numpy().astype(np.uint8)[..., ::-1]
        cv2.imwrite(r'{}/{}.png'.format(opt.save_image_dir, first_name[0]), out_img)

    # 再评估剩余批次
    for (img_inp, img_gt, img_name) in it:

        with torch.no_grad():
            out = net(img_inp)
            mse = ((out - img_gt)**2).mean((2, 3))
            psnr = (1 / mse).log10().mean() * 10

        if opt.config['test']['save']:
            out_img = (out.clip(0, 1)[0] * 255).permute([1, 2, 0]).cpu().numpy().astype(np.uint8)[..., ::-1]
            cv2.imwrite(r'{}/{}.png'.format(opt.save_image_dir, img_name[0]), out_img)

        psnr_list.append(psnr.item())
        logger.info('image name: {}, test psnr: {}'.format(img_name[0], psnr))

    logger.info('testing done, overall psnr: {}'.format(sum(psnr_list) / len(psnr_list)))


def demo(opt, logger):
    demo_loader = import_loader(opt)
    net = import_model(opt)
    net.eval()
    logger.info('start demonstration')
    for img_inp, img_name in demo_loader:

        with torch.no_grad():
            out = net(img_inp)
        out_img = (out.clip(0, 1)[0] * 255).permute([1, 2, 0]).cpu().numpy().astype(np.uint8)[..., ::-1]
        cv2.imwrite(r'{}/{}.png'.format(opt.save_image_dir, img_name[0]), out_img)
        logger.info('image name: {} output generated'.format(img_name[0]))
    logger.info('demonstration done')

def set_random_seed(seed: int):
    """
    设置随机种子，确保训练过程的可复现性
    """
    random.seed(seed)  # Python的随机数
    np.random.seed(seed)  # numpy的随机数
    torch.manual_seed(seed)  # PyTorch的随机数
    torch.cuda.manual_seed(seed)  # GPU随机数
    torch.cuda.manual_seed_all(seed)  # 如果有多个GPU，设置每个GPU的种子
    torch.backends.cudnn.deterministic = True  # 确保卷积操作是确定性的
    torch.backends.cudnn.benchmark = False  # 禁用cudnn的自动调优（对性能有影响）

def convert(opt, logger):
    """将训练态的 model_best.pkl 转为仅 WConv2dPlus 融合后的部署态权重"""
    ckpt_path = os.path.join(opt.save_model_dir, "model_best.pkl")
    deploy_path = os.path.join(opt.save_model_dir, "model_best_deploy.pkl")

    # 构建模型并加载权重
    net = import_model(opt).to(opt.device)
    state_dict = torch.load(ckpt_path, map_location=opt.device)
    net.load_state_dict(state_dict, strict=True)
    net.eval()
    logger.info(f"Loaded training-form checkpoint from {ckpt_path}")

    # 仅对 WConv2dPlus 子模块执行 fuse_reparam_
    with torch.no_grad():
        cnt = 0
        for m in net.modules():
            if isinstance(m, WConv2dPlus):
                m.fuse_reparam_()
                cnt += 1
        logger.info(f"Fused {cnt} WConv2dPlus modules to deploy form.")

    # 保存部署态
    torch.save(net.state_dict(), deploy_path)
    logger.info(f"Converted to deploy mode (WConv2dPlus fused) and saved as {deploy_path}")

if __name__ == "__main__":
    mp.set_start_method('spawn')
    # set_random_seed(10000)
    opt = get_option()
    logger = Logger(opt)

    if opt.task == 'train':
        train(opt, logger)
    elif opt.task == 'convert':
        convert(opt, logger)
    elif opt.task == 'test':
        test(opt, logger)
    elif opt.task == 'demo':
        demo(opt, logger)
    else:
        raise ValueError('unknown task, please choose from [train, test, demo].')
