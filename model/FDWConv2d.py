import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def _gaussian_kernel2d(ks, sigma, device, dtype):
    # 生成归一化高斯核（用于权重平滑）
    ax = torch.arange(ks, device=device, dtype=dtype) - (ks - 1)/2
    xx, yy = torch.meshgrid(ax, ax, indexing='ij')
    k = torch.exp(-(xx**2 + yy**2) / (2*sigma*sigma))
    k = k / k.sum()
    return k.view(1, 1, ks, ks)

def _make_octave_masks(ks, bands, device, dtype):
    # 按 FBM 的 max(|u|,|v|) 阈值做四分之一频率划分（也可自定义）
    # 频率坐标范围 [-0.5, 0.5)
    freqs = torch.fft.fftfreq(ks, d=1.0, device=device)
    fy, fx = torch.meshgrid(freqs, freqs, indexing='ij')
    rho = torch.maximum(fx.abs(), fy.abs())  # max(|u|,|v|)
    # 默认octave阈值：{0, 1/16, 1/8, 1/4, 1/2}
    default = torch.tensor([0., 1/16, 1/8, 1/4, 1/2], device=device, dtype=dtype)
    edges = default if bands == 4 else torch.linspace(0., 0.5, bands+1, device=device, dtype=dtype)
    masks = []
    for b in range(bands):
        m = (rho >= edges[b]) & (rho < edges[b+1])
        masks.append(m.to(dtype).to(device))  # real mask，复数乘法会自动广播
    return masks  # list of [ks, ks]

class WConv2dPlus(nn.Module):
    """
    只改权重、推理折叠为标准 F.conv2d 的可插拔卷积：
    - FB-Reparam（频带重参数化，不增预算）
    - HL-Split（权重高低频分解）
    - Rep-1x1/Identity（结构化重参数）
    """
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=None, dilation=1, groups=1, bias=True,
                 # 三项增强的开关
                 fb_bands=0,         # 0=关闭；典型=4
                 hl_sigma=0.0,       # 0=关闭；如 0.8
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

        # 主核参数
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, ks, ks))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

        # 新增 beta 参数控制原始权重影响力
        self.beta = nn.Parameter(torch.tensor(0.5))  # 初始化为0.5，后续通过sigmoid调整

        # ---- 频带重参数化（只加极少量缩放参数，预算~0） ----
        self.fb_bands = int(fb_bands)
        if self.fb_bands > 0:
            # 每个频带一个缩放系数（也可改成 per-out-channel）
            self.fb_alpha = nn.Parameter(torch.ones(self.fb_bands))
            # 频带掩码注册为 buffer，推理可直接融合
            with torch.no_grad():
                masks = _make_octave_masks(ks, self.fb_bands, device='cpu', dtype=torch.float32)
            self.register_buffer('fb_masks', torch.stack(masks, dim=0), persistent=False)  # [B, ks, ks]

        # ---- 高低频分解（训练期平滑权重；推理折叠） ----
        self.hl_sigma = float(hl_sigma)
        if self.hl_sigma > 0:
            gk = _gaussian_kernel2d(ks, self.hl_sigma, device='cpu', dtype=torch.float32)
            self.register_buffer('hl_gauss', gk, persistent=False)
            # 两个缩放系数
            self.hl_beta_low = nn.Parameter(torch.tensor(1.0))
            self.hl_beta_high = nn.Parameter(torch.tensor(1.0))

        # ---- 结构化重参数（推理前折叠） ----
        self.rep_1x1 = bool(rep_1x1)
        self.rep_identity = bool(rep_identity and in_channels == out_channels and groups == 1)
        if self.rep_1x1:
            self.w1x1 = nn.Parameter(torch.zeros(out_channels, in_channels // groups, 1, 1))
            nn.init.kaiming_uniform_(self.w1x1, a=math.sqrt(5))
        if self.rep_identity:
            self.id_scale = nn.Parameter(torch.zeros(out_channels))  # 可学到残差强度

        # 部署态下的折叠参数
        if deploy:
            self.register_parameter('weight_fused', None)  # 延迟生成
            self.register_parameter('bias_fused', None)

        # 初始化高斯密度函数
        self._init_gaussian_density()

    def _init_gaussian_density(self):
        # 初始化一个高斯密度函数，形状与权重相同，用于加权卷积核
        ks = self.ks
        device = self.weight.device if hasattr(self, 'weight') else 'cpu'
        dtype = self.weight.dtype if hasattr(self, 'weight') else torch.float32
        ax = torch.arange(ks, device=device, dtype=dtype) - (ks - 1)/2
        xx, yy = torch.meshgrid(ax, ax, indexing='ij')
        sigma = ks / 6  # 6 sigma rule for kernel size
        gaussian_density = torch.exp(-(xx**2 + yy**2) / (2*sigma*sigma))
        gaussian_density = gaussian_density / gaussian_density.sum()
        # Register as buffer for usage in forward if needed
        self.register_buffer('gaussian_density', gaussian_density.view(1, 1, ks, ks), persistent=False)

    # —— 核心：只在权重上做操作，最后返回一个等价单核 —— #
    def _get_weight_train(self):
        W = self.weight

        # (1) 频带重参数化：对权重做 FFT -> 掩码分带 -> iFFT -> 带权融合
        if self.fb_bands > 0:
            # [oc, ic, ks, ks] -> 逐对 (oc,ic) 做 2D FFT
            Fw = torch.fft.fft2(W, dim=(-2, -1))
            comps = []
            # [B,1,1,ks,ks] 方便广播
            masks = self.fb_masks.to(Fw.dtype).view(self.fb_bands, 1, 1, self.ks, self.ks)
            for b in range(self.fb_bands):
                Fb = Fw * masks[b]
                Wb = torch.fft.ifft2(Fb, dim=(-2, -1)).real
                comps.append(self.fb_alpha[b] * Wb)
            W = torch.stack(comps, dim=0).sum(dim=0)

        # (2) 高低频分解：Gaussian 平滑得到低频；残差为高频
        if self.hl_sigma > 0:
            oc, ic = W.shape[:2]
            g = self.hl_gauss.to(W.dtype).to(W.device)
            # 对每个 (oc,ic) 子核做深度可分离平滑
            Wv = W.view(oc * ic, 1, self.ks, self.ks)
            W_low = F.conv2d(Wv, g, padding=self.ks // 2, groups=1).view_as(W)
            W_high = W - W_low
            W = self.hl_beta_low * W_low + self.hl_beta_high * W_high

        # (3) 结构化重参：1x1 和 Identity 融合进 kxk 中心
        if self.rep_1x1:
            W_center = torch.zeros_like(W)
            W_center[:, :, self.ks // 2, self.ks // 2] = 1.0
            W = W + self.w1x1 * W_center  # 把1x1嵌入中心
        if self.rep_identity:
            eye = torch.zeros_like(W)
            eye_idx = self.ks // 2
            # 将恒等映射写入中心点（仅当 groups=1）
            for c in range(self.out_channels):
                eye[c, c, eye_idx, eye_idx] = 1.0
            W = W + self.id_scale.view(-1, 1, 1, 1) * eye

        # (4) 使用 beta 参数调整原始权重影响力，beta通过sigmoid激活
        beta_val = torch.sigmoid(self.beta)
        W = beta_val * self.weight + (1 - beta_val) * W

        return W

    @torch.no_grad()
    def fuse_reparam_(self):
        # 生成并缓存部署态的单核与 bias
        W_eff = self._get_weight_train()
        b_eff = self.bias if self.bias is not None else None
        # 注册为参数以便导出
        self.weight_fused = nn.Parameter(W_eff.detach().clone())
        self.bias_fused = nn.Parameter(b_eff.detach().clone()) if b_eff is not None else None
        # 进入部署态
        self.deploy = True
        # 释放训练期参数避免误用
        for name in ['weight', 'w1x1', 'id_scale']:
            if hasattr(self, name) and getattr(self, name) is not None:
                delattr(self, name)

    def forward(self, x):
        if self.deploy and hasattr(self, 'weight_fused'):
            W, b = self.weight_fused, self.bias_fused
        else:
            W, b = self._get_weight_train(), self.bias
        return F.conv2d(x, W, b, self.stride, self.padding, self.dilation, self.groups)
