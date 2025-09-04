import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def _gaussian_kernel2d(ks, sigma, device, dtype):
    '''
    生成归一化2D高斯核（用于权重平滑）,形状 [1, 1, ks, ks]
    对应创新点：用于 HL-Split 中对“卷积核本身”的低通平滑（注意：不是对输入特征做高斯，而是对权重做平滑），进而得到“低频权重”。
    '''
    ax = torch.arange(ks, device=device, dtype=dtype) - (ks - 1)/2 # 构造以核中心为零点的坐标轴 ax；
    xx, yy = torch.meshgrid(ax, ax, indexing='ij') #meshgrid 得到网格坐标 (xx, yy)。
    k = torch.exp(-(xx**2 + yy**2) / (2*sigma*sigma)) 
    k = k / k.sum() #用高斯公式计算核值；k/k.sum() 保证核权重和为 1。
    return k.view(1, 1, ks, ks)

def _make_octave_masks(ks, bands, device, dtype):
    '''
    在频域构造分段的“八度频带掩码”，用 max(|u|,|v|) 作为半径度量，把频平面分成若干壳层。
    按 FBM 的 max(|u|,|v|) 阈值做四分之一频率划分（也可自定义）,频率坐标范围 [-0.5, 0.5)
    对应创新点：这是 FB-Reparam 所需的带划分，支持近零参数成本的频带缩放。
    工程细节：这里把掩码注册成 buffer（后面看到），训练/推理都可直接广播乘法，不参与梯度。
    '''
    freqs = torch.fft.fftfreq(ks, d=1.0, device=device) # fftfreq 给出离散频率坐标；
    fy, fx = torch.meshgrid(freqs, freqs, indexing='ij')
    rho = torch.maximum(fx.abs(), fy.abs())  # rho 代表该点属于哪个频带。 max(|u|,|v|)
    # 默认octave阈值：{0, 1/16, 1/8, 1/4, 1/2}
    default = torch.tensor([0., 1/16, 1/8, 1/4, 1/2], device=device, dtype=dtype)
    edges = default if bands == 4 else torch.linspace(0., 0.5, bands+1, device=device, dtype=dtype) # edges 为分带边界（默认 4 带：01/161/81/41/2）。
    masks = []
    for b in range(bands):
        m = (rho >= edges[b]) & (rho < edges[b+1]) # 每个 m 是一个 [ks, ks] 的布尔掩码，指示某个频段。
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
        '''
        做什么：解析超参数，初始化主卷积核与 bias。默认 padding=“same”（要求奇数核更合适）。
        要点：groups 生效后，in_channels // groups 对应标准分组卷积的每组通道数。
        '''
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

        # ---- 频带重参数化（只加极少量缩放参数，预算~0） ----
        '''
        对应创新点：FB-Reparam：训练期可对频段做可学习缩放，提升核的频率多样性且参数/算力成本极低。
        '''
        self.fb_bands = int(fb_bands)
        if self.fb_bands > 0:
            # 每个频带一个缩放系数,B 个标量（也可改成 per-out-channel）
            self.fb_alpha = nn.Parameter(torch.ones(self.fb_bands))
            # 频带掩码注册为 buffer，推理可直接融合。预计算的频带掩码，作为 buffer（不进梯度、不进 state_dict，因为 persistent=False）。
            with torch.no_grad():
                masks = _make_octave_masks(ks, self.fb_bands, device='cpu', dtype=torch.float32)
            self.register_buffer('fb_masks', torch.stack(masks, dim=0), persistent=False)  # [B, ks, ks]

        # ---- 高低频分解（训练期平滑权重；推理折叠） ----
        '''
        对应创新点：HL-Split：把权重分成低频（平滑）和高频（残差），显式可控地调节两者贡献。
        '''
        self.hl_sigma = float(hl_sigma)
        if self.hl_sigma > 0:
            gk = _gaussian_kernel2d(ks, self.hl_sigma, device='cpu', dtype=torch.float32) # 生成高斯核 hl_gauss；
            self.register_buffer('hl_gauss', gk, persistent=False) 
            # 两个可学习的缩放系数 β_low/β_high 控制低/高频权重的混合比例。
            self.hl_beta_low = nn.Parameter(torch.tensor(1.0))
            self.hl_beta_high = nn.Parameter(torch.tensor(1.0))

        # ---- 结构化重参数（推理前折叠） ----
        '''
        对应创新点：Rep-1×1/Identity：训练时增强线性表达与中心响应；推理时可折叠回 kxk 核中心，不增加部署成本。
        '''
        self.rep_1x1 = bool(rep_1x1)
        self.rep_identity = bool(rep_identity and in_channels == out_channels and groups == 1)
        if self.rep_1x1: # 可选加入 1×1 分支的权重 w1x1；
            self.w1x1 = nn.Parameter(torch.zeros(out_channels, in_channels // groups, 1, 1))
            nn.init.kaiming_uniform_(self.w1x1, a=math.sqrt(5))
        if self.rep_identity: # 可选加入恒等映射的缩放系数 id_scale（仅在 groups==1 且 in=out 时启用）。
            self.id_scale = nn.Parameter(torch.zeros(out_channels))  # 可学到残差强度

        # 部署态下的折叠参数,为折叠后的等效核与 bias 预留参数位。
        if deploy:
            self.register_parameter('weight_fused', None)  # 延迟生成
            self.register_parameter('bias_fused', None)

    # —— 核心：只在权重上做操作，最后返回一个等价单核 —— #
    # 训练态：在权重空间做重参数化
    def _get_weight_train(self):
        W = self.weight # 起点：拿到主核 W（形状 [oc, ic/groups, ks, ks]）。

        # (1) 频带重参数化：对权重做 FFT -> 掩码分带 -> iFFT -> 带权融合
        '''
        FB-Reparam：频域分带缩放再回时域
        做什么（逐行）：
        对每个子核做 2D FFT 得到 Fw；
        用频带掩码逐带截取频谱 Fb；
        iFFT 回时域得到带权重 Wb；
        用可学习缩放 α_b 加权后求和，得到新的 W。
        设计动机：把学习能力分配到不同频带，缓解“并行权重频率响应同质化”的问题；参数量仅为 bands 个标量。
        '''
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

        # (2) 高低频分解：Gaussian 平滑得到低频；残差为高频。对权重做“低通+残差”并可学习混合
        '''
        做什么：
        把 W 展平为 oc*ic 个 2D 核，分别与 hl_gauss 卷积 → 得到低频权重 W_low；
        残差 W_high = W - W_low；
        β_low/β_high 学习两者的权重。
        设计动机：显式控制核的高/低频成分，针对“细节 vs. 结构”的折中，训练期可自动找到合适配比。
        '''
        if self.hl_sigma > 0:
            oc, ic = W.shape[:2]
            g = self.hl_gauss.to(W.dtype).to(W.device)
            # 对每个 (oc,ic) 子核做深度可分离平滑
            Wv = W.view(oc * ic, 1, self.ks, self.ks)
            W_low = F.conv2d(Wv, g, padding=self.ks // 2, groups=1).view_as(W)
            W_high = W - W_low
            W = self.hl_beta_low * W_low + self.hl_beta_high * W_high

        # (3) 结构化重参：1x1 和 Identity 融合进 kxk 中心。在核中心嵌入结构分支
        '''
        做什么：
        1×1 分支：把 w1x1 写入 kxk 的中心位置，相当于把 1×1 卷积折叠到主核中心；
        Identity 分支：在对角通道的中心位置写 1，再乘以可学习的幅度 id_scale，即加入按通道残差。
        设计动机：增强核的线性变换能力和中心响应，同时保证推理时可完全折叠到单核。
        注意上述三步都只改权重，不改输入特征，这就是“权重侧静态重参数化”的核心。
        '''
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

        return W

    '''
    做什么：
    计算等效单核 W_eff 与 b_eff，存入 weight_fused/bias_fused；
    置 deploy=True；删除训练期参数，避免误用（真正实现“推理零开销”）。
    工程注意：
    fb_masks/hl_gauss 是 buffer 且 persistent=False，不会写入权重文件；若想释放显存，可在 deploy 后手动 del 或保持现状。
    在训练阶段调用 fuse 前，注意 optimizer 内部仍持有旧参数引用，推荐在 .eval()+新优化器环境或导出前调用。
    '''
    @torch.no_grad()
    def fuse_reparam_(self): # 无梯度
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

    '''
    做什么：
    训练态：每次用上述三步（FB/HL/Rep）动态生成等效核；
    部署态：直接用已折叠的 weight_fused 做一次标准 F.conv2d。
    结果：与普通卷积完全等价的单次卷积算子（部署态），从而达到零额外 FLOPs / 参数。
    '''
    def forward(self, x):
        if self.deploy and hasattr(self, 'weight_fused'):
            W, b = self.weight_fused, self.bias_fused
        else:
            W, b = self._get_weight_train(), self.bias
        return F.conv2d(x, W, b, self.stride, self.padding, self.dilation, self.groups)
