import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
import math

class AdvancedWConv2d(nn.Module):
    """增强版的WConv2d，提供多种权重增强机制
    
    特点:
    1. 多种权重增强方法
    2. 自适应特征融合
    3. 频域增强
    4. 多尺度处理
    5. 注意力机制
    6. 即插即用设计
    
    Args:
        in_channels (int): 输入通道数
        out_channels (int): 输出通道数
        kernel_size (int): 卷积核大小
        stride (int): 步长
        padding (int): 填充
        groups (int): 分组卷积的组数
        dilation (int): 扩张系数
        bias (bool): 是否使用偏置
        enhancement_methods (list): 使用的增强方法列表
        cache_weight (bool): 是否缓存增强后的权重(用于推理加速)
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1, 
                 groups=1, dilation=1, bias=True, enhancement_methods=None,
                 cache_weight=False):
        super(AdvancedWConv2d, self).__init__()
        
        # 基础参数设置
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.groups = groups
        self.dilation = _pair(dilation)
        self.cache_weight = cache_weight
        
        # 默认增强方法
        if enhancement_methods is None:
            self.enhancement_methods = ['gaussian']
        else:
            self.enhancement_methods = enhancement_methods
            
        # 初始化权重
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, *self.kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
            
        # 初始化增强模块参数
        self._initialize_enhancement_params()
        
        # 权重初始化
        self.reset_parameters()
        
        # 缓存
        self.cached_weight = None
        
    def _initialize_enhancement_params(self):
        """初始化各种增强方法所需的参数"""
        # 高斯增强参数
        if 'gaussian' in self.enhancement_methods:
            self.Phi = nn.Parameter(self._init_gaussian_density())
            self.alpha = nn.Parameter(torch.tensor(0.5))
            
        # 注意力机制参数
        if 'attention' in self.enhancement_methods:
            self.channel_attention = nn.Parameter(torch.ones(self.out_channels, 1, 1, 1))
            self.spatial_attention = nn.Parameter(torch.ones(1, 1, *self.kernel_size))
            
        # 频域增强参数
        if 'frequency' in self.enhancement_methods:
            self.freq_scale = nn.Parameter(torch.ones(self.out_channels, 1, 1, 1))
            self.freq_shift = nn.Parameter(torch.zeros(self.out_channels, 1, 1, 1))
            
        # 多尺度参数
        if 'multi_scale' in self.enhancement_methods:
            self.scale_weights = nn.Parameter(torch.ones(3))  # 3个尺度的权重
            
        # 自适应归一化参数
        if 'adaptive_norm' in self.enhancement_methods:
            self.norm_gamma = nn.Parameter(torch.ones(self.out_channels, 1, 1, 1))
            self.norm_beta = nn.Parameter(torch.zeros(self.out_channels, 1, 1, 1))

    def reset_parameters(self):
        """重置参数"""
        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')
        if self.bias is not None:
            nn.init.zeros_(self.bias)
            
    def _init_gaussian_density(self, sigma=1.0):
        """初始化高斯密度矩阵"""
        center = self.kernel_size[0] // 2
        x = torch.arange(self.kernel_size[0], dtype=torch.float32) - center
        y = torch.arange(self.kernel_size[1], dtype=torch.float32) - center
        xx, yy = torch.meshgrid(x, y)
        gaussian = torch.exp(-(xx.pow(2) + yy.pow(2)) / (2 * sigma ** 2))
        return gaussian / gaussian.sum()

    def _gaussian_enhancement(self, weight):
        """高斯权重增强"""
        # 中央-周围差异
        center = weight[:, :, self.kernel_size[0]//2, self.kernel_size[1]//2]
        diff = weight - center.unsqueeze(2).unsqueeze(3)
        
        # 高斯加权
        weighted = weight * self.Phi
        
        # 融合
        enhanced = self.alpha * (weighted + diff) + (1 - self.alpha) * weight
        return enhanced

    def _attention_enhancement(self, weight):
        """注意力增强"""
        # 通道注意力
        channel_enhanced = weight * self.channel_attention
        
        # 空间注意力
        spatial_enhanced = channel_enhanced * self.spatial_attention
        return spatial_enhanced

    def _frequency_enhancement(self, weight):
        """频域增强"""
        # FFT变换
        fft_weight = torch.fft.fft2(weight)
        
        # 频域调制
        magnitude = torch.abs(fft_weight)
        phase = torch.angle(fft_weight)
        
        # 幅度调制
        enhanced_magnitude = magnitude * self.freq_scale + self.freq_shift
        
        # 重建
        real = enhanced_magnitude * torch.cos(phase)
        imag = enhanced_magnitude * torch.sin(phase)
        enhanced_weight = torch.complex(real, imag)
        
        # IFFT变换
        enhanced = torch.fft.ifft2(enhanced_weight).real
        return enhanced

    def _multi_scale_enhancement(self, weight):
        """多尺度增强"""
        # 原始尺度
        w0 = weight
        
        # 降采样后的权重
        w1 = F.avg_pool2d(weight, 3, stride=1, padding=1)
        w2 = F.avg_pool2d(weight, 5, stride=1, padding=2)
        
        # 加权融合
        enhanced = (self.scale_weights[0] * w0 + 
                   self.scale_weights[1] * w1 + 
                   self.scale_weights[2] * w2)
        return enhanced

    def _adaptive_norm_enhancement(self, weight):
        """自适应归一化增强"""
        # 计算统计量
        mean = weight.mean(dim=[2, 3], keepdim=True)
        std = weight.std(dim=[2, 3], keepdim=True)
        
        # 归一化
        normalized = (weight - mean) / (std + 1e-5)
        
        # 重新调制
        enhanced = self.norm_gamma * normalized + self.norm_beta
        return enhanced

    def get_enhanced_weight(self):
        """获取增强后的权重"""
        if self.training or self.cached_weight is None:
            enhanced_weight = self.weight
            
            # 按顺序应用增强方法
            for method in self.enhancement_methods:
                if method == 'gaussian':
                    enhanced_weight = self._gaussian_enhancement(enhanced_weight)
                elif method == 'attention':
                    enhanced_weight = self._attention_enhancement(enhanced_weight)
                elif method == 'frequency':
                    enhanced_weight = self._frequency_enhancement(enhanced_weight)
                elif method == 'multi_scale':
                    enhanced_weight = self._multi_scale_enhancement(enhanced_weight)
                elif method == 'adaptive_norm':
                    enhanced_weight = self._adaptive_norm_enhancement(enhanced_weight)
            
            if self.cache_weight and not self.training:
                self.cached_weight = enhanced_weight
            
            return enhanced_weight
        else:
            return self.cached_weight

    def forward(self, x):
        """前向传播"""
        enhanced_weight = self.get_enhanced_weight()
        return F.conv2d(x, enhanced_weight, self.bias, 
                       self.stride, self.padding,
                       self.groups, self.dilation)

    def extra_repr(self):
        """额外的字符串表示"""
        s = ('{in_channels}, {out_channels}, kernel_size={kernel_size}'
             ', stride={stride}')
        if self.padding != (0,) * len(self.padding):
            s += ', padding={padding}'
        if self.groups != 1:
            s += ', groups={groups}'
        if self.bias is None:
            s += ', bias=False'
        if self.cache_weight:
            s += ', cache_weight=True'
        s += f', enhancement_methods={self.enhancement_methods}'
        return s.format(**self.__dict__)
