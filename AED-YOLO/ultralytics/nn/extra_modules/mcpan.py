import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ---------------------- 频域处理函数 ----------------------
def dct_2d(x):
    """2D DCT-II（基于FFT加速），输入形状：(B, C, H, W)"""
    b, c, h, w = x.shape
    orig_dtype = x.dtype  # 保存原始数据类型
    x = x.float()  # 临时转换为float32以确保计算精度

    # 预加重因子（DCT-II的FFT实现需要）
    weight_h = torch.cos(torch.arange(h, device=x.device).float() * (torch.pi / (2 * h))).view(1, 1, h, 1)
    weight_w = torch.cos(torch.arange(w, device=x.device).float() * (torch.pi / (2 * w))).view(1, 1, 1, w)
    x_weighted = x * weight_h * weight_w

    # 2D FFT
    fft_x = torch.fft.fft2(x_weighted)

    # 提取实部并缩放
    dct_x = 2 * fft_x.real
    dct_x[:, :, 0, :] /= torch.sqrt(torch.tensor(2.0, device=x.device, dtype=torch.float32))  # 直流分量缩放
    dct_x[:, :, :, 0] /= torch.sqrt(torch.tensor(2.0, device=x.device, dtype=torch.float32))
    dct_x /= torch.sqrt(torch.tensor(h * w, device=x.device, dtype=torch.float32))

    return dct_x.to(orig_dtype)  # 恢复原始数据类型


def idct_2d(x):
    """2D IDCT（DCT-III，基于FFT加速），输入形状：(B, C, H, W)"""
    b, c, h, w = x.shape
    orig_dtype = x.dtype  # 保存原始数据类型
    x = x.float()  # 临时转换为float32以确保计算精度

    # 逆缩放
    x_scaled = x * torch.sqrt(torch.tensor(h * w, device=x.device, dtype=torch.float32))
    x_scaled[:, :, 0, :] *= torch.sqrt(torch.tensor(2.0, device=x.device, dtype=torch.float32))
    x_scaled[:, :, :, 0] *= torch.sqrt(torch.tensor(2.0, device=x.device, dtype=torch.float32))
    x_scaled /= 2

    # 转换为复数进行IFFT
    x_complex = torch.complex(x_scaled, torch.zeros_like(x_scaled))
    ifft_x = torch.fft.ifft2(x_complex)

    # 应用预加重逆因子
    weight_h = torch.cos(torch.arange(h, device=x.device).float() * (torch.pi / (2 * h))).view(1, 1, h, 1)
    weight_w = torch.cos(torch.arange(w, device=x.device).float() * (torch.pi / (2 * w))).view(1, 1, 1, w)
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
        self.conv1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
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
    """整合频域处理和多注意力融合的特征增强模块"""

    def __init__(self, in_channels, cutoff=0.5, ratio=4, flag=True):
        super(FeatureEnhancement, self).__init__()
        self.cutoff = cutoff  # 高通滤波截止频率
        self.flag = flag  # 显式存储 flag，避免 IDE 误判
        # 初始化注意力模块（flag=False，输出注意力权重）
        self.channel_attn = ChannelAttention_HSFPN(in_channels, ratio=ratio, flag=False)
        self.spatial_attn = ELA_HSFPN(in_channels, flag=False)

    def forward(self, x):
        """
        前向传播
        :param x: 输入特征 (B, C, H, W)
        :return: 增强特征或融合权重（由 self.flag 控制）
        """
        # 1. 频域转换（DCT）
        x_dct = dct_2d(x)
        # 2. 高通滤波（保留高频细节）
        x_dct_high = high_pass_filter(x_dct, self.cutoff)
        # 3. 转回空间域（IDCT）
        x_spatial = idct_2d(x_dct_high)
        # 4. 计算注意力权重
        ca_weight = self.channel_attn(x_spatial)  # 通道权重：(B,C,1,1)
        sa_weight = self.spatial_attn(x_spatial)  # 空间权重：(B,C,H,W)
        na_weight = torch.ones_like(x_spatial)  # 无注意力权重：全1

        # 5. 权重融合（相加后 Sigmoid）
        fusion_weight = torch.sigmoid(ca_weight + sa_weight + na_weight)

        # 6. 根据 self.flag 决定返回加权特征或纯权重
        if self.flag:
            return x_spatial * fusion_weight  # 加权特征
        return fusion_weight  # 纯权重

        # 6. 根据标志选择输出类型


