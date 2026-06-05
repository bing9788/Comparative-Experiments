import torch
import torch.nn as nn
import torch.nn.functional as F


class HighFrequencyPathway(nn.Module):
    def __init__(self, in_channels, alpha=0.5):
        super(HighFrequencyPathway, self).__init__()

        # 参数初始化
        self.alpha = alpha

        # 信道路径（Channel Path, CP）
        self.channel_path_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_path_max_pool = nn.AdaptiveMaxPool2d(1)
        self.channel_path_fc = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1)
        )

        # 空间路径（Spatial Path, SP）
        self.spatial_path_conv = nn.Conv2d(in_channels, 1, kernel_size=1)

        # 最终卷积层用于增强特征
        self.final_conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)

    def high_pass_filter(self, x):
        # 高频特征提取器：高通滤波器
        # α控制滤波器的强度
        if self.alpha == 0:
            return x  # 输出原始特征（全通）
        elif self.alpha == 1:
            return torch.zeros_like(x)  # 输出全零（全阻）
        else:
            # 假设这里是一个简单的高通滤波器，抑制低频
            return x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        # 输入 x 的形状为 (B, C, H, W)

        # 1. 高频特征提取器（高通滤波器）
        high_freq_features = self.high_pass_filter(x)

        # 2. 信道路径（Channel Path, CP）
        # A. 全局平均池化 + 1x1卷积
        avg_pool = self.channel_path_avg_pool(high_freq_features)
        avg_pool = self.channel_path_fc(avg_pool)

        # B. 全局最大池化 + 1x1卷积
        max_pool = self.channel_path_max_pool(high_freq_features)
        max_pool = self.channel_path_fc(max_pool)

        # C. 信道注意力权重生成：经过 Sigmoid 激活
        channel_attention = torch.sigmoid(avg_pool + max_pool)

        # 3. 空间路径（Spatial Path, SP）
        # 使用 1x1 卷积生成空间注意力权重
        spatial_attention = torch.sigmoid(self.spatial_path_conv(high_freq_features))

        # 4. 信道路径与空间路径的权重分别与原始特征相乘
        weighted_features = high_freq_features * channel_attention * spatial_attention

        # 5. 加权后的特征经过 3x3 卷积增强
        enhanced_features = self.final_conv(weighted_features)

        return enhanced_features


# 测试模型
if __name__ == "__main__":
    # 假设输入的特征图大小为 (B, C, H, W)
    B, C, H, W = 8, 64, 128, 128  # Batch size, Channels, Height, Width
    alpha = 0.5  # 高通滤波器强度
    model = HighFrequencyPathway(in_channels=C, alpha=alpha)

    # 随机生成输入特征图
    x = torch.randn(B, C, H, W)

    # 前向传播
    output = model(x)
    print(output.shape)  # 输出特征图的形状
