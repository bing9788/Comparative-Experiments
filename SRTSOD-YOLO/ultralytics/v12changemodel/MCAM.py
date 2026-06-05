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


# --------------------------
# 你原有代码的基础Conv模块（补全定义，保持一致）
# --------------------------
class Conv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


# --------------------------
# 改进版 通道注意力（对应原理图：DWConv + PWConv + 池化 + Sigmoid）
# --------------------------
class Channel(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 深度卷积 DWConv
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False)
        # 新增逐点卷积 PWConv（原理图改进点）
        self.pwconv = Conv(dim, dim, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.dwconv(x)
        x = self.pwconv(x)
        x = self.avg_pool(x)
        return self.sigmoid(x)


# --------------------------
# 改进版 空间注意力（对应原理图：1×1卷积 + Sigmoid，移除BN）
# --------------------------
class Spatial(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 直接降维到1通道，移除BN（原理图改进点）
        self.conv = nn.Conv2d(dim, 1, 1, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv(x)
        return self.sigmoid(x)


# --------------------------
# 🔥 核心：多尺度特征互补聚合模块（完全对齐图片原理图）
# --------------------------
class MultiScaleAggregation(nn.Module):
    def __init__(self, dim, dim_out=None):
        super().__init__()
        dim_out = dim_out or dim  # 默认输入输出通道一致
        self.dim = dim

        # ==================== 分支1：多尺度特征提取（核心改进）====================
        # 4种卷积核：7x7、5x5、3x3、1x1，每个输出通道 dim//4
        self.scale7 = Conv(dim, dim // 4, 7, 1, 3)  # 大感受野
        self.scale5 = Conv(dim, dim // 4, 5, 1, 2)  # 中感受野
        self.scale3 = Conv(dim, dim // 4, 3, 1, 1)  # 小感受野
        self.scale1 = Conv(dim, dim // 4, 1)  # 通道融合

        # 多尺度特征拼接后的1×1卷积融合
        self.ms_fuse = Conv(dim, dim, 1)

        # ==================== 分支2：通道引导 / 分支3：空间聚合 ====================
        self.channel_att = Channel(dim)
        self.spatial_att = Spatial(dim)

        # ==================== 最终融合：残差连接 + 3×3卷积 ====================
        self.final_conv = Conv(dim, dim_out, 3, 1, 1)

    def forward(self, x):
        # 1. 提取多尺度特征
        s7 = self.scale7(x)
        s5 = self.scale5(x)
        s3 = self.scale3(x)
        s1 = self.scale1(x)
        # 通道维度拼接
        ms_feat = torch.cat([s7, s5, s3, s1], dim=1)
        # 多尺度特征融合
        ms_feat = self.ms_fuse(ms_feat)

        # 2. 双注意力加权（统一作用于多尺度特征）
        channel_weight = self.channel_att(x)
        spatial_weight = self.spatial_att(x)
        channel_feat = ms_feat * channel_weight
        spatial_feat = ms_feat * spatial_weight

        # 3. 残差融合：原始输入 + 通道增强 + 空间增强（核心改进）
        residual = x + channel_feat + spatial_feat

        # 4. 最终3×3卷积输出
        out = self.final_conv(residual)
        return out


# --------------------------
# 测试代码（验证模块正确性）
# --------------------------


import torch
import torch.nn as nn


# ==================== 基础卷积模块 ====================
# 1×1逐点卷积 (Point-wise Conv)
class PointConv(nn.Module):
    def __init__(self, c1, c2, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, 1, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.ReLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


# 深度卷积 (Depth-wise Conv) 轻量化核心
class DepthConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        return self.bn(self.conv(x))


# 瓶颈卷积 (BottConv) 原理图核心组件
class BottConv(nn.Module):
    def __init__(self, c1, c2, reduction=4):
        super().__init__()
        hidden = c1 // reduction
        self.pw1 = PointConv(c1, hidden)  # 降维
        self.dw = DepthConv(hidden)  # 深度卷积
        self.pw2 = PointConv(hidden, c2, act=False)  # 升维

    def forward(self, x):
        return self.pw2(self.dw(self.pw1(x)))


# 自适应门控模块 (Gate)
class Gate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 1, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.bn(self.conv(x)))


# ==================== 🔥 核心：自适应门控轻量化残差卷积单元 ====================
# 适配YOLO框架：__init__(c1, c2) 解决参数报错问题
class GatedResBlock(nn.Module):
    def __init__(self, c1, c2,act=True):
        super().__init__()
        # 替换为 BatchNorm，彻底解决整除报错
        self.block1 = nn.Sequential(BottConv(c1, c1), nn.BatchNorm2d(c1), nn.ReLU())
        self.block2 = nn.Sequential(BottConv(c1, c1), nn.BatchNorm2d(c1), nn.ReLU())
        self.block3 = nn.Sequential(BottConv(c1, c1), nn.BatchNorm2d(c1), nn.ReLU())
        self.block4 = nn.Sequential(BottConv(c1, c1), nn.BatchNorm2d(c1), nn.ReLU())
        self.gate = Gate(c1)
        self.out = PointConv(c1, c2, act=False) if c1 != c2 else nn.Identity()

    def forward(self, x):
        residual = x
        x1 = self.block1(x)
        x2 = self.block2(x1)
        x3 = self.block3(x1)
        gate_weight = self.gate(x3)
        x_gated = x2 * gate_weight
        x4 = self.block4(x_gated)
        out = x4 + residual
        return self.out(out)





