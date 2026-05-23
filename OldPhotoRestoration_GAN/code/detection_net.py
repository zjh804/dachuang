# 文件名：detection_net.py
# 项目：面向公安历史档案的复合退化检测网络（双阶段第一阶段）
# 功能：基于U-Net + CBAM注意力，检测公安老照片退化区域（划痕、霉斑、印章、折痕、油污）
# 输出：可微分软掩码（0~1连续值），用于双阶段联合修复的可微传递
# 适配：可与GFPGAN/Real-ESRGAN对接，用于联合训练
# 作者：大创项目组

import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# CBAM 注意力模块（Convolutional Block Attention Module）
# 功能：同时做通道注意力 + 空间注意力，强化退化特征、抑制背景
# 立项书关键词：CBAM注意力、增强退化特征提取
# -----------------------------------------------------------------------------
class CBAM(nn.Module):
    def __init__(self,in_channels, reduction=16):
        super(CBAM, self).__init__()
        # 通道注意力：关注“哪些特征图重要”
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels)
        )
        self.sigmoid = nn.Sigmoid()

        # 空间注意力：关注“哪些空间位置重要”
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        # 1. 通道注意力计算
        b, c, h, w = x.size()
        avg_out = self.avg_pool(x).view(b, c)
        avg_out = self.mlp(avg_out).view(b, c, 1, 1)
        max_out = self.max_pool(x).view(b, c)
        max_out = self.mlp(max_out).view(b, c, 1, 1)
        out = avg_out + max_out
        out = self.sigmoid(out)
        x = x * out

        # 2. 空间注意力计算
        avg_sp = torch.mean(x, dim=1, keepdim=True)
        max_sp, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_sp, max_sp], dim=1)
        out = self.conv(out)
        out = self.sigmoid(out)
        x = x * out

        return x

# -----------------------------------------------------------------------------
# U-Net 退化检测网络（Encoder + Decoder + CBAM）
# 功能：输入退化老照片，输出退化区域软掩码（0=正常，1=退化）
# 立项书关键词：U-Net、CBAM、可微分软掩码、退化区域检测
# -----------------------------------------------------------------------------
class UNetDetector(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        """
        初始化退化检测网络
        :param in_channels: 输入通道（3=RGB老照片）
        :param out_channels: 输出通道（1=单通道掩码）
        """
        super(UNetDetector, self).__init__()

        # -------------------------- Encoder（下采样：提取退化特征） --------------------------
        # 第1层：3→64，提取基础边缘/划痕特征
        self.enc1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.cbam1 = CBAM(64)  # 第1层CBAM：强化浅层退化特征

        # 第2层：64→128，提取霉斑/印章特征
        self.pool = nn.MaxPool2d(2)  # 下采样：缩小尺寸、扩大感受野
        self.enc2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.cbam2 = CBAM(128)  # 第2层CBAM：强化深层退化特征

        # -------------------------- Decoder（上采样：还原掩码尺寸） --------------------------
        # 第1层上采样：128→64，恢复细节
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        # 第2层上采样：64→1，输出软掩码
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = nn.Conv2d(32, out_channels, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()  # 输出0~1连续软掩码（可微分）

    def forward(self, x):
        """
        前向传播：输入→Encoder提取特征→Decoder输出掩码
        :param x: 输入RGB图像（batch,3,H,W）
        :return: 退化软掩码（batch,1,H,W），0=正常区域，1=退化区域
        """
        # Encoder 第1层：卷积+BN+ReLU+CBAM
        x1 = F.relu(self.bn1(self.enc1(x)))
        x1 = self.cbam1(x1)

        # Encoder 第2层：下采样+卷积+BN+ReLU+CBAM
        x2 = self.pool(x1)
        x2 = F.relu(self.bn2(self.enc2(x2)))
        x2 = self.cbam2(x2)

        # Decoder 第1层：上采样+拼接+卷积
        x = self.up1(x2)
        x = torch.cat([x, x1], dim=1)  # 跳跃连接：融合浅层细节
        x = F.relu(self.bn3(self.dec1(x)))

        # Decoder 第2层：上采样+卷积+Sigmoid（输出软掩码）
        x = self.up2(x)
        x = self.dec2(x)
        mask = self.sigmoid(x)  # 可微分软掩码，支持端到端训练

        return mask

# -----------------------------------------------------------------------------
# 测试代码（直接运行可验证网络输出）
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # 创建检测网络实例
    model = UNetDetector()
    # 模拟输入：batch=1，3通道，512×512（老照片常用尺寸）
    test_input = torch.randn(1, 3, 512, 512)
    # 前向传播，输出软掩码
    mask = model(test_input)
    # 打印输出形状：应是 [1,1,512,512]
    print(f"退化软掩码输出形状：{mask.shape}")
    # 验证掩码范围：0~1（软掩码特性）
    print(f"掩码最小值：{mask.min().item()}, 掩码最大值：{mask.max().item()}")