import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair

class WConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1, groups=1, dilation=1, bias=False):
        super(WConv2d, self).__init__()

        # 保持原始卷积核参数
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.kernel_size = _pair(kernel_size)
        self.groups = groups
        self.dilation = _pair(dilation)

        # 卷积核初始化
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, *self.kernel_size))
        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')

        # 偏置项
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

        # 可学习的高斯密度函数 (Phi) 和融合比例 (alpha)
        self.Phi = nn.Parameter(self._init_gaussian_density(self.kernel_size[0]))  # Learnable Phi matrix
        self.alpha = nn.Parameter(torch.tensor(0.5))  # Learnable blending factor

    def _init_gaussian_density(self, kernel_size, sigma=1.0):
        """ 初始化高斯密度函数 """
        ax = torch.linspace(-(kernel_size // 2), kernel_size // 2, kernel_size)
        xx, yy = torch.meshgrid(ax, ax)
        d = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        return d / d.sum()  # 归一化

    def get_weight(self):
        
        weighted_weight = self.weight * self.Phi
        adjusted_weight = self.alpha * (weighted_weight) + (1 - self.alpha) * (self.weight)

        return adjusted_weight

    def forward(self, x):
        """ 执行加权卷积操作 """
        return F.conv2d(x, self.get_weight(), bias=self.bias,
                        stride=self.stride, padding=self.padding,
                        groups=self.groups, dilation=self.dilation)

