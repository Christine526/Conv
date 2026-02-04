import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def _gaussian_kernel2d(ks, sigma, device, dtype):
    ax = torch.arange(ks, device=device, dtype=dtype) - (ks - 1)/2 
    xx, yy = torch.meshgrid(ax, ax, indexing='ij') 
    k = torch.exp(-(xx**2 + yy**2) / (2*sigma*sigma)) 
    k = k / k.sum() 
    return k.view(1, 1, ks, ks)

def _make_octave_masks(ks, bands, device, dtype):
    """
    构造八度划分的频率掩码。
    
    八度边界呈几何级数分布: [0, 0.5/2^(B-1), 0.5/2^(B-2), ..., 0.5/2, 0.5]
      - B=2: [0, 1/4, 1/2]
      - B=3: [0, 1/8, 1/4, 1/2] 
      - B=4: [0, 1/16, 1/8, 1/4, 1/2]
    """
    freqs = torch.fft.fftfreq(ks, d=1.0, device=device) 
    fy, fx = torch.meshgrid(freqs, freqs, indexing='ij')
    rho = torch.maximum(fx.abs(), fy.abs())  # 切比雪夫距离
    
    # 通用八度划分：边界为几何级数
    edges = [0.0] + [0.5 / (2 ** (bands - 1 - b)) for b in range(bands)]
    edges = torch.tensor(edges, device=device, dtype=dtype)
    
    masks = []
    for b in range(bands):
        m = (rho >= edges[b]) & (rho < edges[b+1]) 
        masks.append(m.to(dtype).to(device)) 
    return masks  # list of [ks, ks]

# 在主函数调用，而非在本文件调用
# def convert(opt, logger):
#     """将训练态的 model_best.pkl 转为仅 WConv2dPlus 融合后的部署态权重"""
#     ckpt_path = os.path.join(opt.save_model_dir, "model_best.pkl")
#     deploy_path = os.path.join(opt.save_model_dir, "model_best_deploy.pkl")

#     # 构建模型并加载权重
#     net = import_model(opt).to(opt.device)
#     state_dict = torch.load(ckpt_path, map_location=opt.device)
#     net.load_state_dict(state_dict, strict=True)
#     net.eval()
#     logger.info(f"Loaded training-form checkpoint from {ckpt_path}")

#     # 仅对 WConv2dPlus 子模块执行 fuse_reparam_
#     with torch.no_grad():
#         cnt = 0
#         for m in net.modules():
#             if isinstance(m, WConv2dPlus):
#                 m.fuse_reparam_()
#                 cnt += 1
#         logger.info(f"Fused {cnt} WConv2dPlus modules to deploy form.")

#     # 保存部署态
#     torch.save(net.state_dict(), deploy_path)
#     logger.info(f"Converted to deploy mode (WConv2dPlus fused) and saved as {deploy_path}")

class WConv2dPlus(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=None, dilation=1, groups=1, bias=True,
                 fb_bands=0,        
                 hl_sigma=0.0,       
                 rep_1x1=False, rep_identity=False,
                 deploy=False):
        super().__init__()
        ks = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        if padding is None:
            padding = (ks // 2) * dilation

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.ks = ks
        self.stride, self.padding, self.dilation, self.groups = stride, padding, dilation, groups
        self.deploy = deploy

        if deploy:
            # 部署态，仅保留融合态参数
            self.weight = None
            self.bias = None
            self.weight_fused = nn.Parameter(torch.empty(out_channels, in_channels // groups, ks, ks))
            nn.init.kaiming_uniform_(self.weight_fused, a=math.sqrt(5))
            self.bias_fused = nn.Parameter(torch.zeros(out_channels)) if bias else None

            # 训练态才需要的成员不要初始化（避免键名冲突/多余开销）
            self.fb_bands = 0
            self.hl_sigma = 0.0
            self.rep_1x1 = False
            self.rep_identity = False
        else:
            # 训练态
            self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, ks, ks))
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
            self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

            self.fb_bands = int(fb_bands)
            if self.fb_bands > 0:
                self.fb_alpha = nn.Parameter(torch.ones(self.fb_bands))
                with torch.no_grad():
                    masks = _make_octave_masks(ks, self.fb_bands, device='cpu', dtype=torch.float32)
                self.register_buffer('fb_masks', torch.stack(masks, dim=0), persistent=False)  # [B, ks, ks]

            self.hl_sigma = float(hl_sigma)
            if self.hl_sigma > 0:
                gk = _gaussian_kernel2d(ks, self.hl_sigma, device='cpu', dtype=torch.float32) 
                self.register_buffer('hl_gauss', gk, persistent=False) 
                self.hl_beta_low = nn.Parameter(torch.tensor(1.0))
                self.hl_beta_high = nn.Parameter(torch.tensor(1.0))

            self.rep_1x1 = bool(rep_1x1)
            self.rep_identity = bool(rep_identity and in_channels == out_channels and groups == 1)
            if self.rep_1x1: 
                self.w1x1 = nn.Parameter(torch.zeros(out_channels, in_channels // groups, 1, 1))
                nn.init.kaiming_uniform_(self.w1x1, a=math.sqrt(5))
            if self.rep_identity: 
                self.id_scale = nn.Parameter(torch.zeros(out_channels)) 

    def _get_weight_train(self):
        W = self.weight 

        if self.fb_bands > 0:
            # [oc, ic, ks, ks]
            Fw = torch.fft.fft2(W, dim=(-2, -1))
            comps = []
            # [B,1,1,ks,ks] 
            masks = self.fb_masks.to(Fw.dtype).view(self.fb_bands, 1, 1, self.ks, self.ks)
            for b in range(self.fb_bands):
                Fb = Fw * masks[b]
                Wb = torch.fft.ifft2(Fb, dim=(-2, -1)).real
                comps.append(self.fb_alpha[b] * Wb)
            W = torch.stack(comps, dim=0).sum(dim=0)

        if self.hl_sigma > 0:
            oc, ic = W.shape[:2]
            g = self.hl_gauss.to(W.dtype).to(W.device)
            Wv = W.view(oc * ic, 1, self.ks, self.ks)
            W_low = F.conv2d(Wv, g, padding=self.ks // 2, groups=1).view_as(W)
            W_high = W - W_low
            W = self.hl_beta_low * W_low + self.hl_beta_high * W_high

        if self.rep_1x1:
            W_center = torch.zeros_like(W)
            W_center[:, :, self.ks // 2, self.ks // 2] = 1.0
            W = W + self.w1x1 * W_center 
        if self.rep_identity:
            eye = torch.zeros_like(W)
            eye_idx = self.ks // 2
            for c in range(self.out_channels):
                eye[c, c, eye_idx, eye_idx] = 1.0
            W = W + self.id_scale.view(-1, 1, 1, 1) * eye

        return W

    @torch.no_grad()
    def fuse_reparam_(self): 
        W_eff = self._get_weight_train()
        b_eff = self.bias if self.bias is not None else None
        self.weight_fused = nn.Parameter(W_eff.detach().clone())
        self.bias_fused = nn.Parameter(b_eff.detach().clone()) if b_eff is not None else None
        self.deploy = True
        for name in ['weight', 'w1x1', 'id_scale', 'fb_alpha']:
            if hasattr(self, name) and getattr(self, name) is not None:
                delattr(self, name)

    def forward(self, x):
        if self.deploy and hasattr(self, 'weight_fused'):
            W, b = self.weight_fused, self.bias_fused
        else:
            W, b = self._get_weight_train(), self.bias
        return F.conv2d(x, W, b, self.stride, self.padding, self.dilation, self.groups)