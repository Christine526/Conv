import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
import math

class OptimizedWConv2d(nn.Module):
    """优化版的WConv2d，专注于推理效率
    
    优化策略：
    1. 预计算静态权重
    2. 推理时避免重复计算
    3. 轻量级增强方法
    4. 可选的JIT加速
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1, 
                 groups=1, dilation=1, bias=True, enhancement_mode='light'):
        super(OptimizedWConv2d, self).__init__()
        
        # 基础参数设置
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.groups = groups
        self.dilation = _pair(dilation)
        self.enhancement_mode = enhancement_mode
        
        # 初始化权重
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, *self.kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
            
        # 轻量级注意力参数 - 使用广播机制减少参数量
        self.channel_weight = nn.Parameter(torch.ones(out_channels, 1, 1, 1))
        
        # 预计算的高斯核 - 设置为buffer而不是parameter
        gaussian_kernel = self._init_gaussian_kernel()
        self.register_buffer('gaussian_kernel', gaussian_kernel)
        
        # 权重初始化
        self.reset_parameters()
        
        # 缓存
        self.register_buffer('enhanced_weight', None)
        
    def reset_parameters(self):
        """参数初始化"""
        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')
        if self.bias is not None:
            nn.init.zeros_(self.bias)
            
    def _init_gaussian_kernel(self, sigma=1.0):
        """初始化固定的高斯核"""
        center = self.kernel_size[0] // 2
        x = torch.arange(self.kernel_size[0], dtype=torch.float32) - center
        y = torch.arange(self.kernel_size[1], dtype=torch.float32) - center
        xx, yy = torch.meshgrid(x, y)
        gaussian = torch.exp(-(xx.pow(2) + yy.pow(2)) / (2 * sigma ** 2))
        return gaussian / gaussian.sum()

    @torch.jit.unused  # 训练时使用的完整增强
    def _enhance_weight_train(self):
        """训练时的权重增强"""
        weight = self.weight
        
        # 1. 高斯调制 - 使用预计算的高斯核
        weight = weight * self.gaussian_kernel
        
        # 2. 轻量级通道注意力
        weight = weight * self.channel_weight
        
        # 3. 中心增强
        center_weight = weight[:, :, self.kernel_size[0]//2, self.kernel_size[1]//2]
        weight = weight + center_weight.unsqueeze(2).unsqueeze(3) * 0.1
        
        return weight

    @torch.jit.unused  # 推理时使用的轻量级增强
    def _enhance_weight_inference(self):
        """推理时的轻量级权重增强"""
        if self.enhanced_weight is None:
            with torch.no_grad():
                # 只进行必要的增强
                weight = self.weight * self.gaussian_kernel
                weight = weight * self.channel_weight
                self.enhanced_weight = weight
        return self.enhanced_weight

    def forward(self, x):
        """前向传播"""
        # 训练和推理使用不同的增强策略
        if self.training:
            weight = self._enhance_weight_train()
        else:
            weight = self._enhance_weight_inference()
            
        return F.conv2d(x, weight, self.bias, 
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
        return s.format(**self.__dict__)
