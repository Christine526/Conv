import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
import math

class OptimizedWConv2d(nn.Module):
    """优化版的WConv2d，专注于权重增强和重参数化
    
    特点：
    1. 只对卷积权重进行操作
    2. 不对输入和输出进行额外处理
    3. 支持完全重参数化
    4. 推理时等价于单个标准卷积
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1, 
                 groups=1, dilation=1, bias=True):
        super(OptimizedWConv2d, self).__init__()
        
        # 基础参数设置
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.groups = groups
        self.dilation = _pair(dilation)
        
        # 初始化权重
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, *self.kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
            
        # 高斯核 (作为buffer而不是parameter)
        gaussian_kernel = self._init_gaussian_kernel()
        self.register_buffer('gaussian_kernel', gaussian_kernel)
        
        # 权重调制参数 (只作用于权重)
        self.weight_alpha = nn.Parameter(torch.ones(1))
        self.weight_beta = nn.Parameter(torch.zeros(1))
        
        # 权重初始化
        self.reset_parameters()
        
        # 推理时的缓存权重
        self.register_buffer('final_weight', None)
        self.register_buffer('final_bias', None)
        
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

    def _compute_enhanced_weight(self):
        """计算增强的权重
        所有操作都只作用于权重，不涉及输入输出
        """
        # 1. 高斯调制
        weight = self.weight * self.gaussian_kernel.view(1, 1, *self.kernel_size)
        
        # 2. 中心-周围增强
        center_weight = weight[:, :, self.kernel_size[0]//2, self.kernel_size[1]//2]
        center_weight = center_weight.unsqueeze(2).unsqueeze(3)
        weight = self.weight_alpha * weight + self.weight_beta * center_weight
        
        # 3. 处理偏置 (转换为tensor)
        bias = None if self.bias is None else self.bias.data
            
        return weight, bias

    def train(self, mode=True):
        """切换训练/评估模式"""
        if not mode and self.training:  # 从训练模式切换到评估模式
            super().train(mode)
            # 预计算最终权重
            with torch.no_grad():
                self.final_weight, self.final_bias = self._compute_enhanced_weight()
        else:
            super().train(mode)
            # 清除缓存的权重
            self.final_weight = None
            self.final_bias = None
        return self

    def _conv2d_forward(self, x, weight, bias):
        """执行标准卷积操作"""
        return F.conv2d(input=x,
                       weight=weight,
                       bias=bias,
                       stride=self.stride,
                       padding=self.padding,
                       dilation=self.dilation,
                       groups=self.groups)

    def forward(self, x):
        """前向传播
        训练时：动态计算增强权重
        推理时：使用预计算的权重，完全等价于标准卷积
        """
        if self.training:
            # 训练模式：动态计算权重
            weight, bias = self._compute_enhanced_weight()
        else:
            # 推理模式：使用预计算的权重
            weight = self.final_weight
            bias = self.final_bias
            
        # 执行标准卷积操作
        return self._conv2d_forward(x, weight, bias)

    def forward_warm(self, x):
        """warmup阶段的前向传播
        仍然只对权重进行操作
        """
        # 使用原始权重
        bias = None if self.bias is None else self.bias.data
        out1 = self._conv2d_forward(x, self.weight, bias)
        
        # 使用增强权重
        weight, bias = self._compute_enhanced_weight()
        out2 = self._conv2d_forward(x, weight, bias)
        return out1, out2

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