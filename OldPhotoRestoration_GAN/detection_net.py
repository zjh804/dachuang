# 文件名：detection_net.py
# 项目：面向公安历史档案的复合退化检测网络（双阶段第一阶段）
# 功能：基于U-Net + CBAM注意力，检测公安老照片退化区域（划痕、霉斑、印章、折痕、油污）
# 输出：可微分软掩码（0~1连续值），用于双阶段联合修复的可微传递
# 作者：大创项目组

import torch
import torch.nn as nn
import torch.nn.functional as F

"""
注意事项
========

1. 输出是 0~1 的软掩码（float），0 = 正常区域，1 = 退化区域，可以直接参与反向传播。
2. 模型参数量约 3.9M，显存占用不大，普通 GPU（如 RTX 3060）即可训练。
3. 本模块是双阶段联合修复的"第一阶段"，需要和 joint_restorer.py 配合使用：
   detection_net 负责找出哪里坏了，joint_restorer 负责把坏的地方修好。
4. 输入尺寸任意（不限制 512×512），因为全部使用卷积操作，没有全连接层。
"""


# =============================================================================
# CBAM 注意力模块（Convolutional Block Attention Module）
#
# 这个模块做的事情很简单：告诉网络"该重点关注什么"。
# 它分两步走——
#   第一步"通道注意力"：判断哪些特征图更重要。
#     比如：有些特征图专门检测划痕、有些检测霉斑，
#           通道注意力会给"划痕特征图"更高的权重。
#   第二步"空间注意力"：判断画面上哪些位置更重要。
#     比如：照片左上角有一块霉斑，空间注意力会让网络重点关注左上角。
# 两步加起来，网络既能"看对地方"，又能"用对特征"。
# =============================================================================
class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(CBAM, self).__init__()

        # ---------- 通道注意力部分 ----------
        # 用全局平均池化和最大池化，把每个特征图压缩成一个数字，
        # 然后通过一个小 MLP（两层全连接）算出每个特征图的重要性分数。
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels)
        )
        self.sigmoid = nn.Sigmoid()  # 把分数映射到 0~1，用作权重

        # ---------- 空间注意力部分 ----------
        # 把所有特征图在通道方向上取平均和最大，得到两张"重要性地图"，
        # 拼接后用一个 7×7 卷积融合，输出一张单通道的"位置重要性图"。
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        # ---- 第一步：通道注意力 ----
        b, c, h, w = x.size()
        # 全局平均池化 → MLP，得到"平均视角下各通道重要性"
        avg_out = self.avg_pool(x).view(b, c)
        avg_out = self.mlp(avg_out).view(b, c, 1, 1)
        # 全局最大池化 → MLP，得到"最显著特征下各通道重要性"
        max_out = self.max_pool(x).view(b, c)
        max_out = self.mlp(max_out).view(b, c, 1, 1)
        # 两种视角取平均，再用 sigmoid 映射到 0~1
        out = self.sigmoid(avg_out + max_out)
        # 用权重乘以原特征图，重要的通道被放大，不重要的被抑制
        x = x * out

        # ---- 第二步：空间注意力 ----
        # 在通道方向取平均和最大，拼成 2 通道
        avg_sp = torch.mean(x, dim=1, keepdim=True)
        max_sp, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_sp, max_sp], dim=1)
        # 7×7 卷积融合 → sigmoid → 位置重要性权重
        out = self.conv(out)
        out = self.sigmoid(out)
        x = x * out  # 重要的位置被放大，不重要的被抑制

        return x


# =============================================================================
# U-Net 退化检测网络（4 级 Encoder + 4 级 Decoder + 每级 CBAM）
#
# 整体思路：
#   输入一张退化老照片 → 编码器逐层下采样提取特征 → 解码器逐层上采样恢复尺寸 → 输出退化掩码
#
# 为什么用 U-Net？
#   编码器把图片越缩越小，看到的是越来越"全局"的信息（比如整张照片的布局）；
#   解码器再把图片放大回来，恢复到原始尺寸；
#   中间的"跳跃连接"（skip connection）把浅层的细节信息（边缘、纹理）补充给深层，
#   避免上采样后变得模糊。
#
# 4 级分别看什么：
#   第 1 级（64 通道）→ 浅层：边缘、划痕线条、细小纹理
#   第 2 级（128 通道）→ 中层：霉斑形状、印章轮廓
#   第 3 级（256 通道）→ 较深层：折痕走向、油污区域
#   第 4 级（512 通道）→ 最深层：全局语义（这张照片整体退化程度如何）
# =============================================================================
class UNetDetector(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        """
        初始化退化检测网络

        :param in_channels:  输入通道数（3 = RGB 彩色老照片）
        :param out_channels: 输出通道数（1 = 单通道灰度掩码）
        """
        super(UNetDetector, self).__init__()

        # ===================== Encoder（编码器：逐层下采样，提取退化特征） =====================

        # 第 1 级：3→64，感受野最小，抓的是最细的线索——划痕线条、边缘轮廓
        self.enc1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.bn1  = nn.BatchNorm2d(64)
        self.cbam1 = CBAM(64)

        # 第 2 级：64→128，分辨率减半，开始看到中等大小的退化——霉斑、印章
        self.enc2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2  = nn.BatchNorm2d(128)
        self.cbam2 = CBAM(128)

        # 第 3 级：128→256，分辨率再减半，看到更大范围的退化——折痕走向、油污
        self.enc3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3  = nn.BatchNorm2d(256)
        self.cbam3 = CBAM(256)

        # 第 4 级：256→512，分辨率最小，看到的是整张照片的退化"大局观"
        self.enc4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4  = nn.BatchNorm2d(512)
        self.cbam4 = CBAM(512)

        # 每级之间用最大池化缩小尺寸、扩大感受野
        self.pool = nn.MaxPool2d(2)

        # ===================== Decoder（解码器：逐层上采样，恢复掩码尺寸） =====================
        # 每级上采样后，会通过跳跃连接把对应 encoder 的特征拼接进来，
        # 这样上采样时不会丢失浅层的空间细节。

        # 上采样第 4→3 级：512→256，把第 3 级编码器特征拼进来（512+256→512→256）
        self.up4  = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = nn.Conv2d(512, 256, kernel_size=3, padding=1)
        self.bn5  = nn.BatchNorm2d(256)

        # 上采样第 3→2 级：256→128，把第 2 级编码器特征拼进来（256+128→256→128）
        self.up3  = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.bn6  = nn.BatchNorm2d(128)

        # 上采样第 2→1 级：128→64，把第 1 级编码器特征拼进来（128+64→128→64）
        self.up2  = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.bn7  = nn.BatchNorm2d(64)

        # 输出层：64→1，然后过 sigmoid 得到 0~1 的软掩码
        self.final = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        前向传播：输入退化老照片 → 编码提取特征 → 解码输出退化掩码

        :param x: 输入 RGB 图像，形状 (batch, 3, H, W)
        :return:  退化软掩码，形状 (batch, 1, H, W)，0=正常区域，1=退化区域
        """
        # ---- Encoder 逐层下采样 ----

        # 第 1 级：分辨率不变，提取边缘和细纹理
        x1 = F.relu(self.bn1(self.enc1(x)))
        x1 = self.cbam1(x1)

        # 第 2 级：分辨率缩小一半，开始看到中等尺寸的退化
        x2 = self.pool(x1)
        x2 = F.relu(self.bn2(self.enc2(x2)))
        x2 = self.cbam2(x2)

        # 第 3 级：分辨率再缩小一半，看到更大的退化区域
        x3 = self.pool(x2)
        x3 = F.relu(self.bn3(self.enc3(x3)))
        x3 = self.cbam3(x3)

        # 第 4 级：分辨率最小，提取全局语义特征
        x4 = self.pool(x3)
        x4 = F.relu(self.bn4(self.enc4(x4)))
        x4 = self.cbam4(x4)

        # ---- Decoder 逐层上采样 + 跳跃连接 ----

        # 上采样到第 3 级尺寸，拼上 x3（浅层细节）
        x = self.up4(x4)
        x = torch.cat([x, x3], dim=1)   # 跳跃连接：把浅层的细节信息补充给深层，避免模糊
        x = F.relu(self.bn5(self.dec4(x)))

        # 上采样到第 2 级尺寸，拼上 x2
        x = self.up3(x)
        x = torch.cat([x, x2], dim=1)
        x = F.relu(self.bn6(self.dec3(x)))

        # 上采样到第 1 级尺寸，拼上 x1（最细的边缘信息）
        x = self.up2(x)
        x = torch.cat([x, x1], dim=1)
        x = F.relu(self.bn7(self.dec2(x)))

        # 输出：卷积 + sigmoid → 0~1 连续值的软掩码（可微分，支持端到端训练）
        mask = self.sigmoid(self.final(x))

        return mask


# =============================================================================
# 测试代码（直接运行：python detection_net.py）
# =============================================================================
if __name__ == "__main__":
    # 创建检测网络实例
    model = UNetDetector()
    # 模拟输入：batch=1，3通道，512×512
    test_input = torch.randn(1, 3, 512, 512)
    # 前向传播，得到退化软掩码
    mask = model(test_input)
    # 验证输出形状
    print(f"退化软掩码输出形状：{mask.shape}")
    # 验证掩码数值范围（应在 0~1 之间）
    print(f"掩码最小值：{mask.min().item()}, 掩码最大值：{mask.max().item()}")
