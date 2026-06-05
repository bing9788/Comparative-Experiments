import torch
from torch import nn
import math


# 论文题目：MCA: Multidimensional collaborative attention in deep convolutional neural networks for image recognition
# 论文链接：https://www.sciencedirect.com/science/article/pii/S0952197623012630
# 官方github：https://github.com/ndsclark/MCANet/blob/main/ImageNet/mca_module.py
# 代码改进者：一勺汤


class StdPool(nn.Module):
    def __init__(self):
        """
        初始化标准偏差池化模块。
        """
        super(StdPool, self).__init__()

    def forward(self, x):
        """
        前向传播过程，计算输入特征图的标准偏差。

        参数:
        x (torch.Tensor): 输入的特征图，形状为 (b, c, h, w)。

        返回:
        torch.Tensor: 标准偏差特征图，形状为 (b, c, 1, 1)。
        """
        # 获取输入特征图的批量大小和通道数
        b, c, _, _ = x.size()

        # 将特征图展平并计算每个通道的标准偏差
        std = x.view(b, c, -1).std(dim=2, keepdim=True)
        # 调整形状为 (b, c, 1, 1)
        std = std.reshape(b, c, 1, 1)

        return std


class MCAGate(nn.Module):
    def __init__(self, k_size, pool_types=['avg', 'std']):
        """
        初始化 MCA 门控模块。

        参数:
        k_size (int): 卷积核大小。
        pool_types (list): 池化类型列表，支持 'avg'（平均池化）、'max'（最大池化）、'std'（标准偏差池化）。
        """
        super(MCAGate, self).__init__()

        # 创建池化模块列表
        self.pools = nn.ModuleList([])
        for pool_type in pool_types:
            if pool_type == 'avg':
                # 平均池化
                self.pools.append(nn.AdaptiveAvgPool2d(1))
            elif pool_type == 'max':
                # 最大池化
                self.pools.append(nn.AdaptiveMaxPool2d(1))
            elif pool_type == 'std':
                # 标准偏差池化
                self.pools.append(StdPool())
            else:
                raise NotImplementedError

        # 1D 卷积层
        self.conv = nn.Conv2d(1, 1, kernel_size=(1, k_size), stride=1, padding=(0, (k_size - 1) // 2), bias=False)
        # Sigmoid 激活函数
        self.sigmoid = nn.Sigmoid()

        # 可学习的权重参数
        self.weight = nn.Parameter(torch.rand(2))

    def forward(self, x):
        """
        前向传播过程，对输入特征图进行池化、融合、卷积和激活操作。

        参数:
        x (torch.Tensor): 输入的特征图，形状为 (b, c, h, w)。

        返回:
        torch.Tensor: 经过门控处理后的特征图，形状与输入相同。
        """
        # 对输入特征图进行不同类型的池化操作
        feats = [pool(x) for pool in self.pools]

        if len(feats) == 1:
            # 只有一种池化结果
            out = feats[0]
        elif len(feats) == 2:
            # 两种池化结果，进行加权融合
            weight = torch.sigmoid(self.weight)
            out = 1 / 2 * (feats[0] + feats[1]) + weight[0] * feats[0] + weight[1] * feats[1]
        else:
            assert False, "Feature Extraction Exception!"

        # 调整维度顺序
        out = out.permute(0, 3, 2, 1).contiguous()
        # 进行 1D 卷积
        out = self.conv(out)
        # 恢复维度顺序
        out = out.permute(0, 3, 2, 1).contiguous()

        # 应用 Sigmoid 激活函数
        out = self.sigmoid(out)
        # 扩展到与输入相同的形状
        out = out.expand_as(x)

        # 返回门控后的特征图
        return x * out


class StableHighPassFilter(nn.Module):
    def __init__(self, alpha=0.5):
        """
        稳定的高通滤波层，避免尺寸变化
        """
        super(StableHighPassFilter, self).__init__()
        self.alpha = alpha
        self.cached_filters = {}  # 缓存不同尺寸的滤波器

    def create_filter(self, size, device):
        """创建滤波器并缓存"""
        key = f"{size}_{device}"
        if key in self.cached_filters:
            return self.cached_filters[key]

        C, H, W = size
        z = torch.ones(C, H, W, device=device)

        # 创建频率坐标网格
        u = torch.arange(H, device=device).float().view(H, 1)
        v = torch.arange(W, device=device).float().view(1, W)

        # 计算频率权重
        freq_weight = (1 - (1 - u / (H - 1)) * (1 - v / (W - 1)))
        freq_weight = freq_weight.unsqueeze(0).repeat(C, 1, 1)

        # 根据alpha计算滤波器值
        z = 1 - self.alpha * (1 - freq_weight)

        self.cached_filters[key] = z
        return z

    def forward(self, x):
        b, c, h, w = x.shape
        z = self.create_filter((c, h, w), x.device)
        z = z.to(x.device)  # 添加这行
        return x * z.unsqueeze(0)


class MCAGate(nn.Module):
    def __init__(self, kernel_size=3):
        super(MCAGate, self).__init__()
        # 简化的MCA门控实现
        self.conv = nn.Conv2d(1, 1, kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 简化的注意力机制
        b, c, h, w = x.shape
        x_avg = x.mean(dim=1, keepdim=True)  # 通道平均
        attention = self.sigmoid(self.conv(x_avg))
        return x * attention

def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))

class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = self.cv1(x).split((self.c, self.c), 1)
        y = [y[0], y[1]]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))

class Bottleneck_MCA(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = MCALayer(c_)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        """Initializes the C3k module with specified channels, number of layers, and configurations."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(Bottleneck_MCA(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))

# 在c3k=True时，使用Bottleneck_LLSKM特征融合，为false的时候我们使用普通的Bottleneck提取特征
class C3k2_MCAM(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )


class AAttn(nn.Module):
    """
    Area-attention module for YOLO models, providing efficient attention mechanisms.

    This module implements an area-based attention mechanism that processes input features in a spatially-aware manner,
    making it particularly effective for object detection tasks.

    Attributes:
        area (int): Number of areas the feature map is divided.
        num_heads (int): Number of heads into which the attention mechanism is divided.
        head_dim (int): Dimension of each attention head.
        qkv (Conv): Convolution layer for computing query, key and value tensors.
        proj (Conv): Projection convolution layer.
        pe (Conv): Position encoding convolution layer.

    Methods:
        forward: Applies area-attention to input tensor.

    Examples:
        >>> attn = AAttn(dim=256, num_heads=8, area=4)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = attn(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim, num_heads, area=1):
        """
        Initializes an Area-attention module for YOLO models.

        Args:
            dim (int): Number of hidden channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            area (int): Number of areas the feature map is divided, default is 1.
        """
        super().__init__()
        self.area = area

        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        all_head_dim = head_dim * self.num_heads

        self.qkv = Conv(dim, all_head_dim * 3, 1, act=False)
        self.proj = Conv(all_head_dim, dim, 1, act=False)
        self.pe = Conv(all_head_dim, dim, 7, 1, 3, g=dim, act=False)

    def forward(self, x):
        """Processes the input tensor 'x' through the area-attention."""
        B, C, H, W = x.shape
        N = H * W

        qkv = self.qkv(x).flatten(2).transpose(1, 2)
        if self.area > 1:
            qkv = qkv.reshape(B * self.area, N // self.area, C * 3)
            B, N, _ = qkv.shape
        q, k, v = (
            qkv.view(B, N, self.num_heads, self.head_dim * 3)
            .permute(0, 2, 3, 1)
            .split([self.head_dim, self.head_dim, self.head_dim], dim=2)
        )
        attn = (q.transpose(-2, -1) @ k) * (self.head_dim**-0.5)
        attn = attn.softmax(dim=-1)
        x = v @ attn.transpose(-2, -1)
        x = x.permute(0, 3, 1, 2)
        v = v.permute(0, 3, 1, 2)

        if self.area > 1:
            x = x.reshape(B // self.area, N * self.area, C)
            v = v.reshape(B // self.area, N * self.area, C)
            B, N, _ = x.shape

        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        v = v.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        x = x + self.pe(v)
        return self.proj(x)


class ABlock(nn.Module):
    """
    Area-attention block module for efficient feature extraction in YOLO models.

    This module implements an area-attention mechanism combined with a feed-forward network for processing feature maps.
    It uses a novel area-based attention approach that is more efficient than traditional self-attention while
    maintaining effectiveness.

    Attributes:
        attn (AAttn): Area-attention module for processing spatial features.
        mlp (nn.Sequential): Multi-layer perceptron for feature transformation.

    Methods:
        _init_weights: Initializes module weights using truncated normal distribution.
        forward: Applies area-attention and feed-forward processing to input tensor.

    Examples:
        >>> block = ABlock(dim=256, num_heads=8, mlp_ratio=1.2, area=1)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = block(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim, num_heads, mlp_ratio=1.2, area=1):
        """
        Initializes an Area-attention block module for efficient feature extraction in YOLO models.

        This module implements an area-attention mechanism combined with a feed-forward network for processing feature
        maps. It uses a novel area-based attention approach that is more efficient than traditional self-attention
        while maintaining effectiveness.

        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            area (int): Number of areas the feature map is divided.
        """
        super().__init__()

        self.attn = AAttn(dim, num_heads=num_heads, area=area)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(Conv(dim, mlp_hidden_dim, 1), Conv(mlp_hidden_dim, dim, 1, act=False))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        """Initialize weights using a truncated normal distribution."""
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """Forward pass through ABlock, applying area-attention and feed-forward layers to the input tensor."""
        x = x + self.attn(x)
        return x + self.mlp(x)


class A2C2f_MCAM(nn.Module):
    """
    Area-Attention C2f module for enhanced feature extraction with area-based attention mechanisms.

    This module extends the C2f architecture by incorporating area-attention and ABlock layers for improved feature
    processing. It supports both area-attention and standard convolution modes.

    Attributes:
        cv1 (Conv): Initial 1x1 convolution layer that reduces input channels to hidden channels.
        cv2 (Conv): Final 1x1 convolution layer that processes concatenated features.
        gamma (nn.Parameter | None): Learnable parameter for residual scaling when using area attention.
        m (nn.ModuleList): List of either ABlock or C3k modules for feature processing.

    Methods:
        forward: Processes input through area-attention or standard convolution pathway.

    Examples:
        >>> m = A2C2f(512, 512, n=1, a2=True, area=1)
        >>> x = torch.randn(1, 512, 32, 32)
        >>> output = m(x)
        >>> print(output.shape)
        torch.Size([1, 512, 32, 32])
    """

    def __init__(self, c1, c2, n=1, a2=True, area=1, residual=False, mlp_ratio=2.0, e=0.5, g=1, shortcut=True):
        """
        Area-Attention C2f module for enhanced feature extraction with area-based attention mechanisms.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            n (int): Number of ABlock or C3k modules to stack.
            a2 (bool): Whether to use area attention blocks. If False, uses C3k blocks instead.
            area (int): Number of areas the feature map is divided.
            residual (bool): Whether to use residual connections with learnable gamma parameter.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            e (float): Channel expansion ratio for hidden channels.
            g (int): Number of groups for grouped convolutions.
            shortcut (bool): Whether to use shortcut connections in C3k blocks.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        assert c_ % 32 == 0, "Dimension of ABlock be a multiple of 32."

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        self.gamma = nn.Parameter(0.01 * torch.ones(c2), requires_grad=True) if a2 and residual else None
        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock(c_, c_ // 32, mlp_ratio, area) for _ in range(2)))
            if a2
            else C3k(c_, c_, 2, shortcut, g)
            for _ in range(n)
        )

    def forward(self, x):
        """Forward pass through R-ELAN layer."""
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        y = self.cv2(torch.cat(y, 1))
        if self.gamma is not None:
            return x + self.gamma.view(-1, len(self.gamma), 1, 1) * y
        return y



import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ---------------------- 频域处理函数 ----------------------
def dct_2d(x):
    orig_dtype = x.dtype
    x = x.float()  # 临时转换为float32

    # 预加重因子
    weight_h = torch.cos(torch.arange(x.size(2), device=x.device).float() * (torch.pi / (2 * x.size(2)))).view(1, 1, -1,
                                                                                                               1)
    weight_w = torch.cos(torch.arange(x.size(3), device=x.device).float() * (torch.pi / (2 * x.size(3)))).view(1, 1, 1,
                                                                                                               -1)
    x_weighted = x * weight_h * weight_w

    # 2D FFT
    fft_x = torch.fft.fft2(x_weighted)

    # 提取实部并缩放
    dct_x = 2 * fft_x.real
    dct_x[:, :, 0, :] /= torch.sqrt(torch.tensor(2.0, device=x.device))
    dct_x[:, :, :, 0] /= torch.sqrt(torch.tensor(2.0, device=x.device))
    dct_x /= torch.sqrt(torch.tensor(x.size(2) * x.size(3), device=x.device))

    return dct_x.to(orig_dtype)  # 恢复原始数据类型


def idct_2d(x):
    orig_dtype = x.dtype
    x = x.float()  # 临时转换为float32

    # 逆缩放
    x_scaled = x * torch.sqrt(torch.tensor(x.size(2) * x.size(3), device=x.device))
    x_scaled[:, :, 0, :] *= torch.sqrt(torch.tensor(2.0, device=x.device))
    x_scaled[:, :, :, 0] *= torch.sqrt(torch.tensor(2.0, device=x.device))
    x_scaled /= 2

    # 转换为复数进行IFFT
    x_complex = torch.complex(x_scaled, torch.zeros_like(x_scaled))
    ifft_x = torch.fft.ifft2(x_complex)

    # 应用预加重逆因子
    weight_h = torch.cos(torch.arange(x.size(2), device=x.device).float() * (torch.pi / (2 * x.size(2)))).view(1, 1, -1,
                                                                                                               1)
    weight_w = torch.cos(torch.arange(x.size(3), device=x.device).float() * (torch.pi / (2 * x.size(3)))).view(1, 1, 1,
                                                                                                               -1)
    idct_x = ifft_x.real * weight_h * weight_w

    return idct_x.to(orig_dtype)  # 恢复原始数据类型


def high_pass_filter(x, cutoff=0.5):
    """频域高通滤波，保留高频细节，输入：频域特征 (B, C, H, W)"""
    b, c, h, w = x.shape
    orig_dtype = x.dtype  # 保存原始数据类型
    center_h, center_w = h // 2, w // 2
    import math
    max_dist = math.sqrt(center_h ** 2 + center_w ** 2)

    # 计算每个位置到中心的归一化距离
    y = torch.arange(h, device=x.device).view(-1, 1).repeat(1, w).float()
    x_coord = torch.arange(w, device=x.device).view(1, -1).repeat(h, 1).float()
    dist = torch.sqrt((y - center_h) ** 2 + (x_coord - center_w) ** 2)

    # 生成掩码：距离超过cutoff*max_dist的位置保留
    mask = (dist / max_dist) > cutoff
    mask = mask.view(1, 1, h, w).repeat(b, c, 1, 1)

    return (x * mask.float()).to(orig_dtype)  # 恢复原始数据类型


# 在ChannelAttention_HSFPN和ELA_HSFPN中确保数据类型一致
class ChannelAttention_HSFPN(nn.Module):
    """通道注意力模块（flag=True时输出加权特征，False时输出注意力权重）"""

    def __init__(self, in_planes, ratio=4, flag=True):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.conv1 = nn.Conv2d(in_planes, int(in_planes // ratio), 1, bias=False)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(int(in_planes // ratio), in_planes, 1, bias=False)  # 确保输入通道是整数
        self.flag = flag
        self.sigmoid = nn.Sigmoid()
        # 初始化权重
        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.xavier_uniform_(self.conv2.weight)

    def forward(self, x):
        # 确保输入与权重数据类型一致
        if x.dtype != self.conv1.weight.dtype:
            x = x.to(self.conv1.weight.dtype)

        avg_out = self.conv2(self.relu(self.conv1(self.avg_pool(x))))
        max_out = self.conv2(self.relu(self.conv1(self.max_pool(x))))
        attn_weight = self.sigmoid(avg_out + max_out)
        return attn_weight * x if self.flag else attn_weight


class ELA_HSFPN(nn.Module):
    """空间注意力模块（flag=True时输出加权特征，False时输出注意力权重）"""

    def __init__(self, in_planes, flag=True):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))  # 保留高度，压缩宽度到1
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))  # 保留宽度，压缩高度到1
        self.conv1x1 = nn.Sequential(
            nn.Conv1d(in_planes, in_planes, 7, padding=3),
            nn.GroupNorm(16, in_planes),
            nn.Sigmoid()
        )
        self.flag = flag

    def forward(self, x):
        # 确保输入与权重数据类型一致
        if x.dtype != self.conv1x1[0].weight.dtype:
            x = x.to(self.conv1x1[0].weight.dtype)

        b, c, h, w = x.size()
        # 处理高度维度
        x_h = self.pool_h(x).reshape(b, c, h)  # (B,C,H,1) → (B,C,H)
        x_h = self.conv1x1(x_h).reshape(b, c, h, 1)  # (B,C,H) → (B,C,H,1)
        # 处理宽度维度
        x_w = self.pool_w(x).reshape(b, c, w)  # (B,C,1,W) → (B,C,W)
        x_w = self.conv1x1(x_w).reshape(b, c, 1, w)  # (B,C,W) → (B,C,1,W)
        # 空间注意力权重
        spatial_weight = x_h * x_w  # (B,C,H,W)
        return x * spatial_weight if self.flag else spatial_weight


class FeatureEnhancement(nn.Module):
    def __init__(self, in_channels, cutoff=0.5, ratio=4, flag=True, *args, **kwargs):
        super().__init__()
        self.cutoff = cutoff
        self.flag = flag
        self.channel_attn = ChannelAttention_HSFPN(in_channels, ratio=ratio, flag=False)
        self.spatial_attn = ELA_HSFPN(in_channels, flag=False)

        # 保存预期的数据类型（从第一个子模块获取）
        self._expected_dtype = next(self.parameters()).dtype

    def forward(self, x):
        if x.dtype != torch.float32:
            x = x.float()  # 强制转为 float32
        # 后续计算...
        return x.to(self._expected_dtype)  # 确保输出与模型类型一致

        x_dct = dct_2d(x)
        x_dct_high = high_pass_filter(x_dct, self.cutoff)
        x_spatial = idct_2d(x_dct_high)

        # 确保注意力模块的输入类型一致
        ca_weight = self.channel_attn(x_spatial)
        sa_weight = self.spatial_attn(x_spatial)
        na_weight = torch.ones_like(x_spatial)

        fusion_weight = torch.sigmoid(ca_weight + sa_weight + na_weight)
        return x_spatial * fusion_weight if self.flag else fusion_weight





import torch
import torch.nn as nn


def autopad(k, p=None, d=1):
    """自动计算填充值以保持输出尺寸与输入相同"""
    if d > 1:
        k = d * (k - 1) + 1  # 实际卷积核大小（考虑空洞卷积）
    if p is None:
        p = k // 2  # 默认填充为卷积核大小的一半
    return p


class Conv(nn.Module):
    """标准卷积层（包含激活函数）"""

    default_act = nn.SiLU()  # 默认激活函数

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """卷积 + 批归一化 + 激活函数"""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """融合卷积与激活函数（跳过批归一化）"""
        return self.act(self.conv(x))


class ADOWN(nn.Module):
    """
    ADOWN模块用于替换YOLO中的下采样Conv模块，包含以下步骤：
    1. 平均池化（保持尺寸不变）
    2. 通道拆分（分成两个C//2的通道）
    3. 分支1：最大池化 + 1x1卷积
    4. 分支2：3x3卷积（步幅2）
    5. 通道拼接
    """

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """
        初始化ADOWN模块
        :param c1: 输入通道数
        :param c2: 输出通道数（必须是偶数）
        其他参数为了兼容YOLO配置而保留，但不会被使用
        """
        super().__init__()
        # 验证通道数可被2整除
        assert c1 % 2 == 0, f"输入通道数c1({c1})必须是偶数"
        assert c2 % 2 == 0, f"输出通道数c2({c2})必须是偶数"

        # 平均池化层（保持尺寸不变）
        self.avgpool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

        # 分支1: 最大池化 + 1x1卷积
        self.branch1 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            Conv(c1 // 2, c2 // 2, k=1)  # 1x1卷积
        )

        # 分支2: 3x3卷积（步幅2）
        self.branch2 = Conv(c1 // 2, c2 // 2, k=3, s=2, p=1)  # 3x3卷积

    def forward(self, x):
        """前向传播"""
        # 平均池化
        x = self.avgpool(x)

        # 通道拆分
        x1, x2 = torch.chunk(x, chunks=2, dim=1)

        # 处理分支1
        x1 = self.branch1(x1)

        # 处理分支2
        x2 = self.branch2(x2)

        # 通道拼接
        return torch.cat((x1, x2), dim=1)


import torch
import torch.nn as nn
from pytorch_wavelets import DWTForward


class Down_wt(nn.Module):
    def __init__(self, in_ch, out_ch, *args):
        super(Down_wt, self).__init__()
        # Ignore *args as they are not needed for this implementation
        self.wt = DWTForward(J=1, mode='zero', wave='haar')
        self.conv_bn_relu = nn.Sequential(
            nn.Conv2d(in_ch * 4, out_ch, kernel_size=1, stride=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        yL, yH = self.wt(x)
        y_HL = yH[0][:, :, 0, ::]
        y_LH = yH[0][:, :, 1, ::]
        y_HH = yH[0][:, :, 2, ::]
        x = torch.cat([yL, y_HL, y_LH, y_HH], dim=1)
        x = self.conv_bn_relu(x)
        return x


import torch
import torch.nn as nn
from pytorch_wavelets import DWTForward


class Down_wtd(nn.Module):
    def __init__(self, in_ch, out_ch, *args):
        super(Down_wtd, self).__init__()
        # 保留原有哈尔小波变换通道（通道1）
        self.wt = DWTForward(J=1, mode='zero', wave='haar')
        self.wt_conv = nn.Sequential(
            nn.Conv2d(in_ch * 4, out_ch // 2, kernel_size=1, stride=1),  # 输出一半通道
            nn.BatchNorm2d(out_ch // 2),
            nn.ReLU(inplace=True),
        )

        # 新增最大池化+卷积通道（通道2）
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)  # 下采样至1/2尺寸
        self.pool_conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 2, kernel_size=1, stride=1),  # 输出另一半通道
            nn.BatchNorm2d(out_ch // 2),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # 通道1：哈尔小波变换
        yL, yH = self.wt(x)
        y_HL = yH[0][:, :, 0, ::]
        y_LH = yH[0][:, :, 1, ::]
        y_HH = yH[0][:, :, 2, ::]
        wt_out = torch.cat([yL, y_HL, y_LH, y_HH], dim=1)
        wt_out = self.wt_conv(wt_out)

        # 通道2：最大池化+卷积
        pool_out = self.max_pool(x)  # 尺寸与小波变换输出匹配（1/2 H, 1/2 W）
        pool_out = self.pool_conv(pool_out)

        # 合并两个通道（保持总输出通道数为out_ch）
        x = torch.cat([wt_out, pool_out], dim=1)

        return x


import torch
import torch.nn as nn
import torch.nn.functional as F


class CDM(nn.Module):
    def __init__(self, c1, c2, *args, **kwargs):
        super(CDM, self).__init__()

        # 保存输入输出通道数
        self.input_channels = c1
        self.output_channels = c2

        # 计算分割后的通道数
        self.split_channels = c1 // 4

        # 分支1：最大池化 + 1x1卷积
        self.branch1_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.branch1_conv = nn.Conv2d(self.split_channels, self.output_channels, kernel_size=1)

        # 分支2：平均池化 + 1x1卷积
        self.branch2_pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.branch2_conv = nn.Conv2d(self.split_channels, self.output_channels, kernel_size=1)

        # 分支3：3x3卷积（步幅为2）
        self.branch3_conv = nn.Conv2d(self.split_channels, self.output_channels, kernel_size=3, stride=2, padding=1)

        # 分支4：小波变换后的卷积层
        # 小波变换会将通道数变为原来的4倍，所以需要将其减少到output_channels
        self.branch4_conv = nn.Conv2d(4 * self.split_channels, self.output_channels, kernel_size=1)

        # 最终融合层
        self.final_conv = nn.Conv2d(4 * self.output_channels, self.output_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(self.output_channels)
        self.relu = nn.ReLU()

    def haar_wavelet_transform(self, x):
        """Haar小波变换"""
        B, C, H, W = x.shape
        # 使用简单的Haar小波变换，实际上需要实现详细的算法
        low_freq = (x[:, :, ::2, ::2] + x[:, :, 1::2, ::2] + x[:, :, ::2, 1::2] + x[:, :, 1::2, 1::2]) / 4  # 低频
        high_freq1 = (x[:, :, ::2, ::2] - x[:, :, 1::2, ::2]) / 2  # 高频1
        high_freq2 = (x[:, :, ::2, ::2] - x[:, :, ::2, 1::2]) / 2  # 高频2
        high_freq3 = (x[:, :, 1::2, ::2] - x[:, :, 1::2, 1::2]) / 2  # 高频3

        # 将低频和高频拼接在一起
        wavelet_output = torch.cat((low_freq, high_freq1, high_freq2, high_freq3), dim=1)  # 形状[B, 4C, H/2, W/2]

        return wavelet_output

    def forward(self, x):
        # 步骤1：先进行平均池化（保持尺寸不变）
        x_avg_pool = F.adaptive_avg_pool2d(x, x.shape[2:])  # 保持尺寸不变

        # 步骤2：按通道拆分特征图为四部分
        C = x.shape[1]
        x_split = torch.split(x_avg_pool, C // 4, dim=1)  # [C/4, C/4, C/4, C/4]

        # 分支1
        branch1 = self.branch1_conv(self.branch1_pool(x_split[0]))

        # 分支2
        branch2 = self.branch2_conv(self.branch2_pool(x_split[1]))

        # 分支3
        branch3 = self.branch3_conv(x_split[2])

        # 分支4
        branch4_hwt = self.haar_wavelet_transform(x_split[3])
        branch4 = self.branch4_conv(branch4_hwt)  # 将小波变换的输出通道数减少到output_channels

        # 将所有分支拼接
        out = torch.cat((branch1, branch2, branch3, branch4), dim=1)  # [B, 4*output_channels, H/2, W/2]

        # 最后一步：卷积 + BN + ReLU
        out = self.final_conv(out)
        out = self.bn(out)
        out = self.relu(out)

        return out


import torch
import torch.nn as nn
from pytorch_wavelets import DWTForward


class Down_wtdd(nn.Module):
    def __init__(self, in_ch, out_ch, *args):
        super(Down_wtdd, self).__init__()
        # 保留原有哈尔小波变换通道（通道1）
        self.wt = DWTForward(J=1, mode='zero', wave='haar')
        self.wt_conv = nn.Sequential(
            nn.Conv2d(in_ch * 4, out_ch // 2, kernel_size=1, stride=1),  # 输出一半通道
            nn.BatchNorm2d(out_ch // 2),
            nn.ReLU(inplace=True),
        )

        # 新增平均池化+卷积通道（通道2）
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)  # 下采样至1/2尺寸
        self.pool_conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 2, kernel_size=1, stride=1),  # 输出另一半通道
            nn.BatchNorm2d(out_ch // 2),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # 通道1：哈尔小波变换
        yL, yH = self.wt(x)
        y_HL = yH[0][:, :, 0, ::]
        y_LH = yH[0][:, :, 1, ::]
        y_HH = yH[0][:, :, 2, ::]
        wt_out = torch.cat([yL, y_HL, y_LH, y_HH], dim=1)
        wt_out = self.wt_conv(wt_out)

        # 通道2：平均池化+卷积
        pool_out = self.avg_pool(x)  # 尺寸与小波变换输出匹配（1/2 H, 1/2 W）
        pool_out = self.pool_conv(pool_out)

        # 合并两个通道（保持总输出通道数为out_ch）
        x = torch.cat([wt_out, pool_out], dim=1)

        return x





import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd


class Attention(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, groups=1, reduction=0.0625, kernel_num=4, min_channel=16):
        super(Attention, self).__init__()
        attention_channel = max(int(in_planes * reduction), min_channel)
        self.kernel_size = kernel_size
        self.kernel_num = kernel_num
        self.temperature = 1.0

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(in_planes, attention_channel, 1, bias=False)
        self.bn = nn.BatchNorm2d(attention_channel)
        self.relu = nn.ReLU(inplace=True)

        self.channel_fc = nn.Conv2d(attention_channel, in_planes, 1, bias=True)
        self.func_channel = self.get_channel_attention

        if in_planes == groups and in_planes == out_planes:  # depth-wise convolution
            self.func_filter = self.skip
        else:
            self.filter_fc = nn.Conv2d(attention_channel, out_planes, 1, bias=True)
            self.func_filter = self.get_filter_attention

        if kernel_size == 1:  # point-wise convolution
            self.func_spatial = self.skip
        else:
            self.spatial_fc = nn.Conv2d(attention_channel, kernel_size * kernel_size, 1, bias=True)
            self.func_spatial = self.get_spatial_attention

        if kernel_num == 1:
            self.func_kernel = self.skip
        else:
            self.kernel_fc = nn.Conv2d(attention_channel, kernel_num, 1, bias=True)
            self.func_kernel = self.get_kernel_attention

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            if isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def update_temperature(self, temperature):
        self.temperature = temperature

    @staticmethod
    def skip(_):
        return 1.0

    def get_channel_attention(self, x):
        channel_attention = torch.sigmoid(self.channel_fc(x).view(x.size(0), -1, 1, 1) / self.temperature)
        return channel_attention

    def get_filter_attention(self, x):
        filter_attention = torch.sigmoid(self.filter_fc(x).view(x.size(0), -1, 1, 1) / self.temperature)
        return filter_attention

    def get_spatial_attention(self, x):
        spatial_attention = self.spatial_fc(x).view(x.size(0), 1, 1, 1, self.kernel_size, self.kernel_size)
        spatial_attention = torch.sigmoid(spatial_attention / self.temperature)
        return spatial_attention

    def get_kernel_attention(self, x):
        kernel_attention = self.kernel_fc(x).view(x.size(0), -1, 1, 1, 1, 1)
        kernel_attention = F.softmax(kernel_attention / self.temperature, dim=1)
        return kernel_attention

    def forward(self, x):
        x = self.avgpool(x)
        x = self.fc(x)
        x = self.bn(x)
        x = self.relu(x)
        return self.func_channel(x), self.func_filter(x), self.func_spatial(x), self.func_kernel(x)


class ODConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1,
                 reduction=0.0625, kernel_num=4):
        super(ODConv, self).__init__()
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.kernel_num = kernel_num
        self.attention = Attention(in_planes, out_planes, kernel_size, groups=groups,
                                   reduction=reduction, kernel_num=kernel_num)
        self.weight = nn.Parameter(torch.randn(kernel_num, out_planes, in_planes//groups, kernel_size, kernel_size),
                                   requires_grad=True)
        self._initialize_weights()

        if self.kernel_size == 1 and self.kernel_num == 1:
            self._forward_impl = self._forward_impl_pw1x
        else:
            self._forward_impl = self._forward_impl_common

    def _initialize_weights(self):
        for i in range(self.kernel_num):
            nn.init.kaiming_normal_(self.weight[i], mode='fan_out', nonlinearity='relu')

    def update_temperature(self, temperature):
        self.attention.update_temperature(temperature)

    def _forward_impl_common(self, x):
        # Multiplying channel attention (or filter attention) to weights and feature maps are equivalent,
        # while we observe that when using the latter method the models will run faster with less gpu memory cost.
        channel_attention, filter_attention, spatial_attention, kernel_attention = self.attention(x)
        batch_size, in_planes, height, width = x.size()
        x = x * channel_attention
        x = x.reshape(1, -1, height, width)
        aggregate_weight = spatial_attention * kernel_attention * self.weight.unsqueeze(dim=0)
        aggregate_weight = torch.sum(aggregate_weight, dim=1).view(
            [-1, self.in_planes // self.groups, self.kernel_size, self.kernel_size])
        output = F.conv2d(x, weight=aggregate_weight, bias=None, stride=self.stride, padding=self.padding,
                          dilation=self.dilation, groups=self.groups * batch_size)
        output = output.view(batch_size, self.out_planes, output.size(-2), output.size(-1))
        output = output * filter_attention
        return output

    def _forward_impl_pw1x(self, x):
        channel_attention, filter_attention, spatial_attention, kernel_attention = self.attention(x)
        x = x * channel_attention
        output = F.conv2d(x, weight=self.weight.squeeze(dim=0), bias=None, stride=self.stride, padding=self.padding,
                          dilation=self.dilation, groups=self.groups)
        output = output * filter_attention
        return output

    def forward(self, x):
        return self._forward_impl(x)


# 论文地址：https://arxiv.org/pdf/2208.03641.pdf
# 代码地址：https://github.com/LabSAINT/SPD-Conv

import torch
import torch.nn as nn


def autopad(k, p=None, d=1):
    """自动填充计算"""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


# 论文地址：https://arxiv.org/pdf/2208.03641.pdf
# 代码地址：https://github.com/LabSAINT/SPD-Conv

import torch
import torch.nn as nn


# 自动填充函数，用于确保卷积操作后输出的特征图尺寸与输入相同
def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """计算填充大小，使得卷积操作后输出尺寸与输入相同。

    参数:
        k (int or list): 卷积核大小
        p (int or list, optional): 填充大小，默认为None
        d (int or list, optional): 膨胀因子，默认为1

    返回:
        p (int or list): 计算后的填充大小
    """
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # 计算实际卷积核大小
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # 自动计算填充大小
    return p


# 定义SPDConv类，继承自nn.Module
class SPDConv(nn.Module):
    """标准卷积层，支持多种参数配置，包括输入通道数、输出通道数、卷积核大小、步幅、填充、分组、膨胀因子和激活函数。

    参数:
        c1 (int): 输入通道数
        c2 (int): 输出通道数
        k (int, optional): 卷积核大小，默认为1
        s (int, optional): 步幅，默认为1
        p (int or list, optional): 填充大小，默认为None
        g (int, optional): 分组数，默认为1
        d (int or list, optional): 膨胀因子，默认为1
        act (bool or nn.Module, optional): 是否使用激活函数，默认为True
    """
    default_act = nn.SiLU()  # 默认激活函数为SiLU

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """初始化卷积层。

        参数:
            c1 (int): 输入通道数
            c2 (int): 输出通道数
            k (int, optional): 卷积核大小，默认为1
            s (int, optional): 步幅，默认为1
            p (int or list, optional): 填充大小，默认为None
            g (int, optional): 分组数，默认为1
            d (int or list, optional): 膨胀因子，默认为1
            act (bool or nn.Module, optional): 是否使用激活函数，默认为True
        """
        super().__init__()
        c1 = c1 * 4  # 将输入通道数乘以4
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)  # 定义卷积层
        self.bn = nn.BatchNorm2d(c2)  # 定义批量归一化层
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()  # 定义激活函数

    def forward(self, x):
        """前向传播函数，对输入进行卷积、批量归一化和激活操作。

        参数:
            x (torch.Tensor): 输入张量

        返回:
            torch.Tensor: 处理后的张量
        """
        # 将输入张量按通道维度进行切片并拼接，增加通道数
        x = torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1)
        # 应用卷积、批量归一化和激活函数
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """前向传播函数（融合版本），对输入进行卷积和激活操作，不包含批量归一化。

        参数:
            x (torch.Tensor): 输入张量

        返回:
            torch.Tensor: 处理后的张量
        """
        # 将输入张量按通道维度进行切片并拼接，增加通道数
        x = torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1)
        # 应用卷积和激活函数
        return self.act(self.conv(x))


import torch.nn as nn
import torch.nn.functional as F
import torch
from timm.layers import CondConv2d

__all__ = ['C2f_DynamicConv', 'DynamicConv']


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))


class DynamicConv(nn.Module):
    """ Dynamic Conv layer
    """

    def __init__(self, in_features, out_features, kernel_size=1, stride=1, padding='', dilation=1,
                 groups=1, bias=False, num_experts=4):
        super().__init__()
        # print('+++', num_experts)
        self.routing = nn.Linear(in_features, num_experts)
        self.cond_conv = CondConv2d(in_features, out_features, kernel_size, stride, padding, dilation,
                                    groups, bias, num_experts)

    def forward(self, x):
        pooled_inputs = F.adaptive_avg_pool2d(x, 1).flatten(1)  # CondConv routing
        routing_weights = torch.sigmoid(self.routing(pooled_inputs))
        x = self.cond_conv(x, routing_weights)
        return x


class Bottleneck_DynamicConv(nn.Module):
    # Standard bottleneck with DCN
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):  # ch_in, ch_out, shortcut, groups, kernels, expand
        super().__init__()
        c_ = int(c2 * e)  # hidden channels

        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = DynamicConv(c_, c2, k[1], 1, groups=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f_DynamicConv(nn.Module):
    # CSP Bottleneck with 2 convolutions
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansion
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck_DynamicConv(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


if __name__ == "__main__":
    # Generating Sample image
    image_size = (1, 64, 224, 224)
    image = torch.rand(*image_size)

    # Model
    model = C2f_DynamicConv(64, 64)

    out = model(image)
    print(out.size())


class CBS(Conv):
    """
    Conv + BatchNorm + SiLU (default activation)，即 YOLOv5 中的 CBS 模块。
    继承自 YOLOv11 的 Conv 类，默认使用 SiLU 激活函数。
    """

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1):
        """
        初始化 CBS 模块（Conv+BN+SiLU）。

        Args:
            c1 (int): 输入通道数。
            c2 (int): 输出通道数。
            k (int): 卷积核大小。
            s (int): 步长。
            p (int, optional): 填充。
            g (int): 分组数。
            d (int): 膨胀率。
        """
        super().__init__(c1, c2, k, s, p, g, d, act=True)  # act=True 启用默认的 SiLU


from ultralytics.nn.modules.conv  import Conv, DWConv, GhostConv, LightConv, RepConv, autopad, DWConv


class MFAM(nn.Module):
    """
    多尺度特征聚合模块 (Multi-scale Feature Aggregation Module)
    严格对齐需求：
    - 分支1: DWConv 3x3
    - 分支2: DWConv 5x5
    - 分支3: DWConv 1x7 + 7x1
    - 分支4: DWConv 1x9 + 9x1
    - 分支5: 1x1深度卷积（非恒等映射）
    - 输出: 1x1 Conv 融合所有分支
    """

    def __init__(self, c1: int, c2: int):
        """
        初始化MFAM模块

        Args:
            c1 (int): 输入通道数
            c2 (int): 输出通道数
        """
        super().__init__()
        # 所有分支的通道数与输入一致
        self.c = c1

        # 分支1: DWConv 3x3
        self.dw_conv3x3 = DWConv(c1, c1, k=3, act=True)
        # 分支2: DWConv 5x5
        self.dw_conv5x5 = DWConv(c1, c1, k=5, act=True)
        # 分支3: DWConv 1x7 + 7x1
        self.dw_conv1x7 = DWConv(c1, c1, k=(1, 7), act=True)
        self.dw_conv7x1 = DWConv(c1, c1, k=(7, 1), act=True)
        # 分支4: DWConv 1x9 + 9x1
        self.dw_conv1x9 = DWConv(c1, c1, k=(1, 9), act=True)
        self.dw_conv9x1 = DWConv(c1, c1, k=(9, 1), act=True)
        # 分支5: 1x1深度卷积（非恒等映射，明确使用1x1 DWConv）
        self.dw_conv1x1 = DWConv(c1, c1, k=1, act=True)

        # 输出融合：1x1 Conv整合所有分支
        self.conv1x1 = Conv(c1 * 5, c2, k=1, act=True)  # 5个分支，每个c1通道

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播流程：
        1. 输入特征分5条分支处理
        2. 各分支结果相加（分支3和4是两个卷积的和）
        3. 所有分支结果拼接后用1x1 Conv融合
        """
        # 分支1: 3x3 DWConv
        x1 = self.dw_conv3x3(x)
        # 分支2: 5x5 DWConv
        x2 = self.dw_conv5x5(x)
        # 分支3: 1x7 + 7x1 DWConv（顺序执行）
        x3 = self.dw_conv7x1(self.dw_conv1x7(x))
        # 分支4: 1x9 + 9x1 DWConv（顺序执行）
        x4 = self.dw_conv9x1(self.dw_conv1x9(x))
        # 分支5: 1x1 DWConv（非恒等映射）
        x5 = self.dw_conv1x1(x)

        # 拼接所有分支结果（5个分支，每个c1通道）
        x_cat = torch.cat([x1, x2, x3, x4, x5], dim=1)

        # 1x1 Conv融合特征并调整通道数
        return self.conv1x1(x_cat)

class DASI(nn.Module):
    def __init__(self, in_channels_high, out_channels, in_channels_low=0, in_channels_mid=0):
        super(DASI, self).__init__()
        self.in_channels_high = in_channels_high
        self.out_channels = out_channels

        # 低层次特征处理（调整通道数）
        if in_channels_low == 0:
            self.conv_low = nn.Identity()
        else:
            self.conv_low = nn.Conv2d(in_channels_low, in_channels_high, kernel_size=3, stride=1, padding=1)

        # 中间特征处理（调整通道数）
        if in_channels_mid == 0:
            self.conv_mid = nn.Identity()
        else:
            self.conv_mid = nn.Conv2d(in_channels_mid, in_channels_high, kernel_size=1, stride=1)

        # 高层次特征处理（调整通道数 + 上采样到中间特征尺寸）
        self.conv_high = nn.Conv2d(in_channels_high, in_channels_high, kernel_size=1, stride=1)
        # 上采样因子根据中间特征尺寸动态计算（假设高层次尺寸是中间的 1/2）
        self.bilinear = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)  # 20->40

        # 注意力机制
        self.attention_conv = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels_high, in_channels_high // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels_high // 4, in_channels_high, kernel_size=1),
            nn.Sigmoid()
        )

        # 输出层
        self.merge_conv = nn.Conv2d(in_channels_high * 3, out_channels, kernel_size=1, stride=1)
        self.final_bn = nn.BatchNorm2d(out_channels)
        self.final_relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x_high, x_low, x_mid = x

        # 1. 调整低层次特征：通道数 + 下采样到中间尺寸（80->40）
        x_low_processed = self.conv_low(x_low)  # 通道数: in_channels_high
        x_low_processed = F.interpolate(x_low_processed, size=x_mid.shape[2:], mode='bilinear')  # 80x80->40x40

        # 2. 调整中间特征：通道数（保持尺寸 40x40）
        x_mid_processed = self.conv_mid(x_mid)  # 通道数: in_channels_high

        # 3. 调整高层次特征：通道数 + 上采样到中间尺寸（20->40）
        x_high_processed = self.conv_high(x_high)  # 通道数: in_channels_high
        x_high_upsampled = self.bilinear(x_high_processed)  # 20x20->40x40

        # 4. 生成注意力权重（基于中间特征）
        attention = self.attention_conv(x_mid_processed)  # [B, in_channels_high, 1, 1]

        # 5. 特征融合（带注意力的加权求和）
        fused = (
            x_low_processed * attention +
            x_high_upsampled * (1 - attention) +
            x_mid_processed
        )

        # 6. 合并三分支特征（通道拼接）
        merged = torch.cat([x_low_processed, x_mid_processed, x_high_upsampled], dim=1)  # 通道数: 3*in_channels_high

        # 7. 输出处理：调整通道数 + 尺寸不变
        out = self.merge_conv(merged)  # 通道数: out_channels
        out = self.final_bn(out)
        out = self.final_relu(out)

        return out


class IEMA(nn.Module):
    """
    特征分组与多分支处理模块
    """

    def __init__(self, c1: int, c2: int, groups: int = 16):
        super().__init__()
        self.groups = groups
        self.c1 = c1
        self.c2 = c2

        # Feature Grouping部分 - 修正池化操作
        self.x_avg_pool = nn.AdaptiveAvgPool2d((1, None))  # [B, C, 1, W]
        self.y_avg_pool = nn.AdaptiveAvgPool2d((None, 1))  # [B, C, H, 1]

        # 1x1卷积调整通道数
        self.x_conv = Conv(c1, c1, k=1, s=1, act=True)
        self.y_conv = Conv(c1, c1, k=1, s=1, act=True)

        # 合并后的卷积
        self.concat_conv = Conv(c1 * 2, c1, k=1, s=1, act=True)

        # Parallel Subnetworks部分
        branch_channels = c1 // groups
        self.dwconv_3x3 = DWConv(branch_channels, branch_channels, k=3, s=1, act=True)
        self.dwconv_1x5 = DWConv(branch_channels, branch_channels, k=(1, 5), s=1, act=True)
        self.dwconv_5x1 = DWConv(branch_channels, branch_channels, k=(5, 1), s=1, act=True)

        self.identity = nn.Identity()
        merged_channels = branch_channels * 4
        self.merge_conv = Conv(merged_channels, c1, k=1, s=1, act=True)  # 使用普通Conv调整通道数

        # Cross-spatial Lasting部分
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=c1)
        self.avg_pool_x = nn.AdaptiveAvgPool2d((1, None))
        self.avg_pool_y = nn.AdaptiveAvgPool2d((None, 1))
        self.softmax_x = nn.Softmax(dim=-1)
        self.softmax_y = nn.Softmax(dim=-2)

        # 后续重加权等操作
        self.sigmoid_1 = nn.Sigmoid()
        self.rewight_1 = nn.Conv2d(c1, c1, kernel_size=1, stride=1)
        self.sigmoid_2 = nn.Sigmoid()
        self.rewight_2 = nn.Conv2d(c1, c2, kernel_size=1, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播逻辑
        """
        batch_size, channels, height, width = x.size()

        # 水平方向池化: [B, C, 1, W]
        x_x_pool = self.x_avg_pool(x)
        x_x_pool = self.x_conv(x_x_pool)

        # 垂直方向池化: [B, C, H, 1]
        x_y_pool = self.y_avg_pool(x)
        x_y_pool = self.y_conv(x_y_pool)

        # 关键修正: 将两个特征调整为相同尺寸
        x_x_pool = nn.functional.interpolate(x_x_pool, size=(height, width), mode='bilinear', align_corners=False)
        x_y_pool = nn.functional.interpolate(x_y_pool, size=(height, width), mode='bilinear', align_corners=False)

        # 现在可以安全地拼接
        concat_feature = torch.cat([x_x_pool, x_y_pool], dim=1)
        grouped_feature = self.concat_conv(concat_feature)

        # 张量拆分
        split_features = torch.split(grouped_feature, grouped_feature.size(1) // self.groups, dim=1)

        # 并行分支处理
        branch_3x3 = self.dwconv_3x3(split_features[0]) if split_features else None
        branch_1x5 = self.dwconv_1x5(split_features[1]) if len(split_features) > 1 else None
        branch_5x1 = self.dwconv_5x1(split_features[2]) if len(split_features) > 2 else None
        branch_identity = self.identity(split_features[3]) if len(split_features) > 3 else None

        # 合并分支
        merged_branches = [b for b in [branch_3x3, branch_1x5, branch_5x1, branch_identity] if b is not None]
        merged_feature = torch.cat(merged_branches, dim=1) if merged_branches else x
        merged_feature = self.merge_conv(merged_feature)

        # Cross-spatial Lasting
        gn_feature = self.group_norm(merged_feature)
        x_pool = self.avg_pool_x(gn_feature)
        y_pool = self.avg_pool_y(gn_feature)
        x_softmax = self.softmax_x(x_pool)
        y_softmax = self.softmax_y(y_pool)
        mul_x_feature = gn_feature * x_softmax
        mul_y_feature = gn_feature * y_softmax
        cross_feature = mul_x_feature + mul_y_feature

        # 重加权输出
        sigmoid_1_out = self.sigmoid_1(cross_feature)
        rewight_1_out = self.rewight_1(sigmoid_1_out)
        add_feature = x + rewight_1_out  # 残差连接
        sigmoid_2_out = self.sigmoid_2(add_feature)
        out = self.rewight_2(sigmoid_2_out)

        return out


import math
import torch
import numpy as np
import torch.nn as nn
import torch_dct as DCT
import torch.nn.functional as F
from einops import rearrange
from mmcv.cnn import ConvModule
from mmcv.runner import BaseModule, auto_fp16



# ------------------------------------------------------------------#
# Spatial Path of HFP
# Only p1&p2 use dct to extract high_frequency response
# ------------------------------------------------------------------#
class DctSpatialInteraction(BaseModule):
    def __init__(self,
                 in_channels,
                 ratio=[0.25,0.25],
                 isdct=True,
                 init_cfg=dict(
                     type='Xavier', layer='Conv2d', distribution='uniform')):
        super(DctSpatialInteraction, self).__init__(init_cfg)
        self.ratio = ratio
        self.isdct = isdct  # true when in p1&p2 # false when in p3&p4
        if not self.isdct:
            self.spatial1x1 = nn.Sequential(
                *[ConvModule(in_channels, 1, kernel_size=1, bias=False)]
            )

    def forward(self, x):
        _, _, h0, w0 = x.size()
        if not self.isdct:
            return x * torch.sigmoid(self.spatial1x1(x))
        idct = DCT.dct_2d(x, norm='ortho')
        weight = self._compute_weight(h0, w0, self.ratio).to(x.device)
        weight = weight.view(1, h0, w0).expand_as(idct)
        dct = idct * weight  # filter out low-frequency features
        dct_ = DCT.idct_2d(dct, norm='ortho')  # generate spatial mask
        return x * dct_

    def _compute_weight(self, h, w, ratio):
        h0 = int(h * 0.01)
        w0 = int(w * 0.01)
        weight = torch.ones((h, w), requires_grad=False)
        weight[:h0, :w0] = 0
        return weight


# ------------------------------------------------------------------#
# Channel Path of HFP
# Only p1&p2 use dct to extract high_frequency response
# ------------------------------------------------------------------#
class DctChannelInteraction(BaseModule):
    def __init__(self,
                 in_channels,
                 patch,
                 ratio=[0.25,0.25],
                 isdct=True,
                 init_cfg=dict(
                     type='Xavier', layer='Conv2d', distribution='uniform')
                 ):
        super(DctChannelInteraction, self).__init__(init_cfg)
        self.in_channels = in_channels
        self.h = int(patch[0])
        self.w = int(patch[1])
        self.ratio = ratio
        self.isdct = isdct
        self.channel1x1 = nn.Sequential(
            *[ConvModule(in_channels, in_channels, kernel_size=1, groups=32, bias=False)],
        )
        self.channel2x1 = nn.Sequential(
            *[ConvModule(in_channels, in_channels, kernel_size=1, groups=32, bias=False)],
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        n, c, h, w = x.size()
        if not self.isdct:  # true when in p1&p2 # false when in p3&p4
            amaxp = F.adaptive_max_pool2d(x, output_size=(1, 1))
            aavgp = F.adaptive_avg_pool2d(x, output_size=(1, 1))
            channel = self.channel1x1(self.relu(amaxp)) + self.channel1x1(self.relu(aavgp))  # 2025 03 15 szc
            return x * torch.sigmoid(self.channel2x1(channel))

        idct = DCT.dct_2d(x, norm='ortho')
        weight = self._compute_weight(h, w, self.ratio).to(x.device)
        weight = weight.view(1, h, w).expand_as(idct)
        dct = idct * weight  # filter out low-frequency features
        dct_ = DCT.idct_2d(dct, norm='ortho')

        amaxp = F.adaptive_max_pool2d(dct_, output_size=(self.h, self.w))
        aavgp = F.adaptive_avg_pool2d(dct_, output_size=(self.h, self.w))
        amaxp = torch.sum(self.relu(amaxp), dim=[2, 3]).view(n, c, 1, 1)
        aavgp = torch.sum(self.relu(aavgp), dim=[2, 3]).view(n, c, 1, 1)

        # channel = torch.cat([self.channel1x1(aavgp), self.channel1x1(amaxp)], dim = 1) # TODO: The values of aavgp and amaxp appear to be on different scales. Add is a better choice instead of concate.
        channel = self.channel1x1(amaxp) + self.channel1x1(aavgp)  # 2025 03 15 szc
        return x * torch.sigmoid(self.channel2x1(channel))

    def _compute_weight(self, h, w, ratio):
        h0 = int(h * 0.01)
        w0 = int(w * 0.01)
        weight = torch.ones((h, w), requires_grad=False)
        weight[:h0, :w0] = 0
        return weight

    # ------------------------------------------------------------------#


# High Frequency Perception Module HFP
# ------------------------------------------------------------------#
class HFP(BaseModule):
    def __init__(self,
                 in_channels,
                 ratio=[0.25,0.25],
                 patch=(8, 8),
                 isdct=True,
                 init_cfg=dict(
                     type='Xavier', layer='Conv2d', distribution='uniform')):
        super(HFP, self).__init__(init_cfg)
        self.spatial = DctSpatialInteraction(in_channels, ratio=ratio, isdct=isdct)
        self.channel = DctChannelInteraction(in_channels, patch=patch, ratio=ratio, isdct=isdct)
        self.out = nn.Sequential(
            *[ConvModule(in_channels, in_channels, kernel_size=3, padding=1),
              nn.GroupNorm(32, in_channels)]
        )

    def forward(self, x):
        spatial = self.spatial(x)  # output of spatial path
        channel = self.channel(x)  # output of channel path
        return self.out(spatial + channel)


import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== 通道注意力模块 ====================
class ChannelAttention(nn.Module):
    """通道注意力模块（类似SE但使用平均+最大池化）"""

    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        # 平均池化分支
        avg_out = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        # 最大池化分支
        max_out = self.fc(self.max_pool(x).view(b, c)).view(b, c, 1, 1)
        # 合并
        out = avg_out + max_out
        return self.sigmoid(out)


# ==================== 轻量级自注意力模块 ====================
class SelfAttention(nn.Module):
    """轻量级自注意力模块，支持多头"""

    def __init__(self, in_channels, heads=1):
        super(SelfAttention, self).__init__()
        self.heads = heads
        self.scale = (in_channels // heads) ** -0.5

        self.qkv = nn.Conv2d(in_channels, in_channels * 3, 1, bias=False)
        self.proj = nn.Conv2d(in_channels, in_channels, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        # 生成Q, K, V
        qkv = self.qkv(x).reshape(b, 3, self.heads, c // self.heads, h * w)
        qkv = qkv.permute(1, 0, 2, 4, 3)  # [3, b, heads, hw, c//heads]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 计算注意力
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        # 输出
        out = (attn @ v).transpose(2, 3).reshape(b, c, h, w)
        out = self.proj(out)

        return out + x  # 残差连接


# ==================== 空间注意力模块 ====================
class SpatialAttention(nn.Module):
    """空间注意力模块（通道池化+卷积）"""

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1

        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 平均池化和最大池化
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # 拼接
        pool_out = torch.cat([avg_out, max_out], dim=1)

        # 卷积生成空间权重
        spatial_weights = self.conv(pool_out)
        return x * self.sigmoid(spatial_weights)


# ==================== 像素-通道协同增强机制 (PA模块) ====================
class PixelChannelEnhance(nn.Module):
    """像素-通道协同增强机制，包含反射填充7×7分组卷积和1×1逐点卷积"""

    def __init__(self, in_channels, kernel_size=7, groups=4):
        super(PixelChannelEnhance, self).__init__()
        padding = kernel_size // 2

        # 7×7分组卷积（反射填充）
        self.group_conv = nn.Conv2d(
            in_channels * 2,  # 原始特征和融合特征拼接
            in_channels * 2,
            kernel_size=kernel_size,
            padding=padding,
            groups=groups * 2,  # 分组数加倍
            padding_mode='reflect',
            bias=False
        )
        self.bn = nn.BatchNorm2d(in_channels * 2)

        # 生成注意力权重的1×1卷积
        self.attn_conv = nn.Conv2d(in_channels * 2, in_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

        # 最后的1×1逐点卷积
        self.pointwise_conv = nn.Conv2d(in_channels, in_channels, 1, bias=False)

    def forward(self, fused_feat, original_feat):
        """
        Args:
            fused_feat: 融合后的特征图 [B, C, H, W]
            original_feat: 原始输入特征图 [B, C, H, W]
        """
        # 通道维度拼接
        concat = torch.cat([original_feat, fused_feat], dim=1)

        # 7×7分组卷积 + BN
        conv_out = self.group_conv(concat)
        conv_out = self.bn(conv_out)

        # 生成注意力权重
        attn_weights = self.attn_conv(conv_out)
        attn_weights = self.sigmoid(attn_weights)

        # 对原始特征加权
        weighted_feat = original_feat * attn_weights

        # 最后的逐点卷积
        out = self.pointwise_conv(weighted_feat)

        return out


# ==================== MDPE主模块 ====================
class MDPE(nn.Module):
    """
    多维度像素增强注意力模块（Multi-dimensional Pixel Enhancement）
    论文实现：通道动态阈值分割 + 双分支处理（自注意力/空间注意力） + 像素-通道协同增强
    """

    def __init__(self, c1, c2=None, reduction=16, alpha=1.0, sa_kernel=7, pe_groups=4, heads=1):
        super(MDPE, self).__init__()

        # 处理输入输出通道
        if c2 is None:
            c2 = c1

        self.in_channels = c1
        self.out_channels = c2

        # 如果输入输出通道不同，添加调整层
        if c1 != c2:
            self.channel_adjust = nn.Conv2d(c1, c2, 1, bias=False)
        else:
            self.channel_adjust = nn.Identity()

        # 1×1卷积调整（可选，根据论文图示）
        self.conv_1x1 = nn.Conv2d(c2, c2, 1, bias=False)

        # 通道注意力模块
        self.ca1 = ChannelAttention(c2, reduction)
        self.ca2 = ChannelAttention(c2, reduction)

        # 超参数
        self.alpha = alpha

        # 注意力模块
        self.self_attn = SelfAttention(c2, heads)
        self.sa = SpatialAttention(sa_kernel)

        # 像素-通道协同增强模块
        self.pixel_enhance = PixelChannelEnhance(c2, sa_kernel, pe_groups)

        # 双分支融合的1×1卷积
        self.fuse_conv = nn.Conv2d(c2, c2, 1, bias=False)

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """安全的权重初始化，避免None偏置错误"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif hasattr(m, 'weight') and m.weight is not None:
                if hasattr(m, 'reset_parameters'):
                    m.reset_parameters()

    def forward(self, x):
        x_adjusted = self.channel_adjust(x)
        original_feat = x_adjusted.clone()
        x_conv = self.conv_1x1(x_adjusted)

        ca_weights = self.ca1(x_conv)  # [B,C,1,1]

        # 获取原始特征图的空间尺寸
        b, c, h_orig, w_orig = x_conv.shape

        ca_weights_flat = ca_weights.view(b, c)
        mu = ca_weights_flat.mean(dim=1, keepdim=True)
        sigma = ca_weights_flat.std(dim=1, keepdim=True)
        tau = mu + self.alpha * sigma
        mask_high = (ca_weights_flat > tau).unsqueeze(-1).unsqueeze(-1)
        mask_low = ~mask_high

        f_high = x_conv * mask_high
        f_low = x_conv * mask_low

        # 使用 x_conv 的尺寸进行池化（实际上尺寸已经相同，但为了防止广播错误，保持显式）
        f_high = F.adaptive_avg_pool2d(f_high, (h_orig, w_orig))
        f_low = F.adaptive_avg_pool2d(f_low, (h_orig, w_orig))

        # 分支处理
        if mask_high.sum() > 0:
            f_high = self.self_attn(f_high)
        if mask_low.sum() > 0:
            f_low = self.sa(f_low)

        fused = f_high + f_low
        fused = self.fuse_conv(fused)

        ca2_weights = self.ca2(fused)  # [B,C,1,1]
        fused_weighted = fused * ca2_weights

        enhanced = self.pixel_enhance(fused_weighted, original_feat)
        out = original_feat + enhanced
        return out


import torch
import torch.nn as nn

class EU(nn.Module):
    """增强单元：DWConv → BN → ReLU → PWConv → BN → ReLU"""
    def __init__(self, c1, c2=None, kernel_size=3, stride=1, padding=1):
        super().__init__()
        if c2 is None:
            c2 = c1
        self.dwconv = nn.Conv2d(c1, c1, kernel_size, stride, padding,
                                groups=c1, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.pwconv = nn.Conv2d(c1, c2, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.dwconv(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.pwconv(out)
        out = self.bn2(out)
        out = self.relu(out)
        return out


class FEM(nn.Module):
    """
    特征增强模块（FEM）- 完全兼容 YOLO parse_model 传参
    YOLO 调用: FEM(c1, c2, ratio, flag)  其中 c2 会被忽略（强制输出通道 = c1）
    flag=True  -> 返回注意力加权后的特征图（输入通道数不变）
    flag=False -> 返回 Sigmoid 注意力权重（单通道）
    支持旧式调用: FEM(in_planes, ratio=4, flag=True)
    """
    def __init__(self, *args, **kwargs):
        super().__init__()
        # ---------- 智能参数解析 ----------
        if len(args) == 1 and isinstance(args[0], int):
            # 手动调用: FEM(in_planes)
            c1 = args[0]
            ratio = kwargs.get('ratio', 4)
            flag = kwargs.get('flag', True)
        elif len(args) >= 2:
            # YOLO 调用: FEM(c1, c2, ...)
            c1 = args[0]
            # c2 忽略（可以是任何占位值，如 0, -1, 4）
            # 提取 ratio 和 flag
            ratio = 4
            flag = True
            if len(args) > 2:
                if isinstance(args[2], (int, float)):
                    ratio = int(args[2])
                elif isinstance(args[2], bool):
                    flag = args[2]
            if len(args) > 3:
                if isinstance(args[3], bool):
                    flag = args[3]
        else:
            raise ValueError("FEM requires at least one argument (input channels)")

        # 从 kwargs 覆盖（可选）
        ratio = kwargs.get('ratio', ratio)
        flag = kwargs.get('flag', flag)
        ratio = max(1, int(ratio))
        self.flag = flag

        hidden_planes = max(1, c1 // ratio)        # 1x1 降维通道数

        # 网络结构
        self.eu = EU(c1, c1)                       # EU 单元，保持分辨率
        self.conv1x1 = nn.Conv2d(c1, hidden_planes, 1, bias=False)
        self.bn1x1 = nn.BatchNorm2d(hidden_planes)
        self.relu1x1 = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool2d(2, 2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        self.attn_conv = nn.Conv2d(hidden_planes, 1, 3, padding=1, bias=False)
        self.attn_bn = nn.BatchNorm2d(1)
        self.sigmoid = nn.Sigmoid()

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        identity = x
        out = self.eu(x)
        out = self.conv1x1(out)
        out = self.bn1x1(out)
        out = self.relu1x1(out)

        # 分支A：池化 → 上采样
        branch_a = self.maxpool(out)
        branch_a = self.upsample(branch_a)
        # 分支B：上采样 → 池化
        branch_b = self.upsample(out)
        branch_b = self.maxpool(branch_b)

        fused = branch_a + branch_b
        attn = self.attn_conv(fused)
        attn = self.attn_bn(attn)
        attn = self.sigmoid(attn)          # [B, 1, H, W]

        if not self.flag:
            return attn                    # 仅返回注意力权重
        return attn * identity             # 加权特征图

class Multiply(nn.Module):
    """逐元素乘法，用于 YAML 中的 Multiply 操作"""
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x[0] * x[1]