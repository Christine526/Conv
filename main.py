import torch
import numpy as np
import cv2
import lpips 
from tqdm import tqdm
from logger import Logger
from option import get_option
from data import import_loader
from loss import import_loss
from model import import_model
import multiprocessing as mp
import random
import os
import torch.nn.functional as F
from model.FDConv import WConv2dPlus
from thop import profile


os.environ['CUDA_VISIBLE_DEVICES'] = '2'


import time
import copy
# ----- utils for feature spectrum vis -----
import numpy as np
import matplotlib.pyplot as plt
import os

def _feat_spectrum_2d(feat, apply_hann=True):
    """
    feat: [B,C,H,W] (一般 B=1)
    返回：空间特征(通道均值)与对数频谱 (fftshift)
    """
    x = feat[0].detach().float().cpu().numpy()    # [C,H,W]
    spatial = x.mean(axis=0)
    if apply_hann:
        hann = np.hanning(spatial.shape[0])[:,None] * np.hanning(spatial.shape[1])[None,:]
        spatial = spatial * hann.astype(np.float32)
    F = np.fft.fft2(spatial)
    P = np.abs(F)**2
    P = np.fft.fftshift(P)
    spec_log = np.log10(P + 1e-12)

    # 归一化到[0,1]便于显示
    spat_v = (spatial - spatial.min()) / (spatial.max() - spatial.min() + 1e-12)
    spec_v = (spec_log - spec_log.min()) / (spec_log.max() - spec_log.min() + 1e-12)
    return spat_v, spec_v

def _save_feat_and_spectrum(tensor, out_png, title=""):
    spat, spec = _feat_spectrum_2d(tensor, apply_hann=True)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    axes[0].imshow(spat, cmap='viridis'); axes[0].set_title(f"{title} Feature"); axes[0].axis('off')
    axes[1].imshow(spec, cmap='jet');     axes[1].set_title(f"{title} Spectrum"); axes[1].axis('off')
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close()

def register_layer_output_hook(model, module, out_prefix):
    def _hook(_m, _inp, out):
        _save_feat_and_spectrum(out, out_prefix + ".png", title=os.path.basename(out_prefix))
    h = module.register_forward_hook(_hook)
    return h
# ----- end vis utils -----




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

# ------------------------- SSIM (pure PyTorch) -------------------------
def _gaussian_1d(window_size: int, sigma: float, device, dtype):
    ax = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2
    gauss = torch.exp(-(ax ** 2) / (2 * sigma * sigma))
    return gauss / gauss.sum()

def _create_gaussian_window(window_size: int, channel: int, device, dtype, sigma: float = 1.5):
    g1d = _gaussian_1d(window_size, sigma, device, dtype)
    g2d = torch.outer(g1d, g1d)
    window = g2d.expand(channel, 1, window_size, window_size).contiguous()
    return window

@torch.no_grad()
def ssim_pt(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0, window_size: int = 11, sigma: float = 1.5):
    """
    x, y: BxCxHxW, in [0,1] (data_range = 1.0)
    return: per-image SSIM, shape (B,)
    """
    assert x.shape == y.shape and x.dim() == 4
    B, C, H, W = x.shape
    device, dtype = x.device, x.dtype
    pad = window_size // 2
    window = _create_gaussian_window(window_size, C, device, dtype, sigma)

    mu_x = F.conv2d(x, window, padding=pad, groups=C)
    mu_y = F.conv2d(y, window, padding=pad, groups=C)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, window, padding=pad, groups=C) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=pad, groups=C) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=C) - mu_xy

    # 常用常数（L=1）
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2))
    # 按通道和空间取均值 -> 每张图一个分数
    ssim_per_img = ssim_map.mean(dim=[1, 2, 3])
    return ssim_per_img
# ----------------------------------------------------------------------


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
    net = import_model(opt).to(opt.device)

    # # 选“第 k 个” DSRC 层（同一位置用于对比）
    # def _nth_module(model, cls, k=0):
    #     i = 0
    #     for m in model.modules():
    #         if isinstance(m, cls):
    #             if i == k:
    #                 return m
    #             i += 1
    #     raise ValueError(f"No {cls.__name__} at index {k}")

    # root = net.module if hasattr(net, "module") else net

    # for i, (name, m) in enumerate(root.named_modules()):
    #     if isinstance(m, WConv2dPlus):
    #         print(i, name, getattr(m, "stride", None), getattr(m, "ks", None))
    
    # hooks = []

    # for k in [0, 1, 2, 3, 4, 5]:   # 任选若干层序号
    #     target = _nth_module(net, WConv2dPlus, k)
    #     hooks.append(register_layer_output_hook(
    #         net, target, os.path.join("/home/zhouzhiyan-uestc/workspace/Conv", f"featviz/test_layer{k}_DSRC")
    #     ))

        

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

    logger.info(f"[test] Param(K)={params_k:.3f}, GFLOPs={gflops:.3f}, "
                f"avg_infer_time={time_ms:.3f}ms")

    # 初始化 LPIPS
    lpips_fn = lpips.LPIPS(net='vgg').to(opt.device).eval()
    logger.info('LPIPS (VGG) initialized.')

    psnr_list, ssim_list, lpips_list = [], [], []
    logger.info('start testing')

    # ---------- 先评估第一批，避免“偷吃” ----------
    with torch.no_grad():
        inp = first_inp.to(opt.device, non_blocking=True)
        gt  = first_gt.to(opt.device,  non_blocking=True)
        out = net(inp)

        # 为了数值稳定，指标统一 clamp 到 [0,1]
        out_c = out.clamp(0, 1)
        gt_c  = gt.clamp(0, 1)

        # PSNR（保持你原有口径：先按通道/空间算 MSE 再取均值）
        mse = ((out_c - gt_c) ** 2).mean((2, 3))  # BxC
        psnr = (1.0 / mse).log10().mean(dim=1) * 10  # B
        # 如果你希望“跨通道/空间整体 MSE”的严谨口径，请改用：
        # mse = ((out_c - gt_c) ** 2).mean(dim=[1, 2, 3])  # B
        # psnr = 10 * torch.log10(1.0 / mse)

        # SSIM（纯 PyTorch 实现，范围[0,1] 越大越好）
        ssim_val = ssim_pt(out_c, gt_c, data_range=1.0)  # B

        # LPIPS（需要 -1~1，越小越好）
        if lpips_fn is not None:
            o_lp = out_c * 2 - 1
            g_lp = gt_c  * 2 - 1
            if o_lp.size(1) == 1:  # LPIPS 期望 3 通道
                o_lp = o_lp.repeat(1, 3, 1, 1)
                g_lp = g_lp.repeat(1, 3, 1, 1)
            lp = lpips_fn(o_lp, g_lp).view(-1)  # B
        else:
            lp = None

        # 记录
        psnr_list.extend(psnr.detach().cpu().tolist())
        ssim_list.extend(ssim_val.detach().cpu().tolist())
        if lp is not None:
            lpips_list.extend(lp.detach().cpu().tolist())
    
    # for h in hooks: h.remove()

    # 单图日志（兼容 batch_size=1 的常见用法）
    logger.info('image name: {}, PSNR: {:.3f}, SSIM: {:.3f}{}'.format(
        first_name[0],
        psnr_list[-1],
        ssim_list[-1],
        "" if lpips_fn is None else f", LPIPS: {lpips_list[-1]:.3f}"
    ))
    if opt.config['test']['save']:
        out_img = (out_c[0] * 255).permute([1, 2, 0]).detach().cpu().numpy().astype(np.uint8)[..., ::-1]
        cv2.imwrite(r'{}/{}.png'.format(opt.save_image_dir, first_name[0]), out_img)

    # ---------- 再评估剩余批次 ----------
    for (img_inp, img_gt, img_name) in it:
        with torch.no_grad():
            inp = img_inp.to(opt.device, non_blocking=True)
            gt  = img_gt.to(opt.device,  non_blocking=True)
            out = net(inp)

            out_c = out.clamp(0, 1)
            gt_c  = gt.clamp(0, 1)

            mse = ((out_c - gt_c) ** 2).mean((2, 3))  # BxC
            psnr = (1.0 / mse).log10().mean(dim=1) * 10  # B
            # 严谨口径（可选）：
            # mse = ((out_c - gt_c) ** 2).mean(dim=[1,2,3])
            # psnr = 10 * torch.log10(1.0 / mse)

            ssim_val = ssim_pt(out_c, gt_c, data_range=1.0)

            if lpips_fn is not None:
                o_lp = out_c * 2 - 1
                g_lp = gt_c  * 2 - 1
                if o_lp.size(1) == 1:
                    o_lp = o_lp.repeat(1, 3, 1, 1)
                    g_lp = g_lp.repeat(1, 3, 1, 1)
                lp = lpips_fn(o_lp, g_lp).view(-1)
            else:
                lp = None

            # 记录
            psnr_list.extend(psnr.detach().cpu().tolist())
            ssim_list.extend(ssim_val.detach().cpu().tolist())
            if lp is not None:
                lpips_list.extend(lp.detach().cpu().tolist())

            # 单图保存 & 日志（默认一图一批）
            if opt.config['test']['save']:
                out_img = (out_c[0] * 255).permute([1, 2, 0]).detach().cpu().numpy().astype(np.uint8)[..., ::-1]
                cv2.imwrite(r'{}/{}.png'.format(opt.save_image_dir, img_name[0]), out_img)

            logger.info('image name: {}, PSNR: {:.3f}, SSIM: {:.3f}{}'.format(
                img_name[0],
                psnr_list[-1],
                ssim_list[-1],
                "" if lpips_fn is None else f", LPIPS: {lpips_list[-1]:.3f}"
            ))

    # ---------- 汇总 ----------
    mean_psnr = float(np.mean(psnr_list)) if psnr_list else float('nan')
    mean_ssim = float(np.mean(ssim_list)) if ssim_list else float('nan')
    mean_lpips = float(np.mean(lpips_list)) if lpips_list else float('nan')

    if lpips_fn is None:
        logger.info('testing done, overall -> PSNR: {:.3f}, SSIM: {:.3f}'.format(mean_psnr, mean_ssim))
    else:
        logger.info('testing done, overall -> PSNR: {:.3f}, SSIM: {:.3f}, LPIPS: {:.3f}'.format(
            mean_psnr, mean_ssim, mean_lpips))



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
