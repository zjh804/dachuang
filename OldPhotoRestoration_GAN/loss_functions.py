# 文件名：loss_functions.py
# 项目：面向公安历史档案照片的双阶段联合修复网络 — 损失函数模块
# 功能：提供多种损失函数，组合使用让修复后的老照片既清晰又自然
# 作者：大创项目组

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

"""
注意事项
========

1. 首次运行会自动下载 VGG16 预训练权重（约 528MB），需要联网，后续会缓存到本地。
2. 各损失权重（w_l1、w_masked 等）可以调整，默认值适用于大多数场景：
     - 如果修复图偏模糊，可以适当提高 w_perceptual（感知损失权重）
     - 如果退化区域修复不充分，可以适当提高 w_masked（掩码加权 L1 权重）
3. MaskedL1Loss 需要额外的 soft_mask 输入（由 detection_net.py 的 UNetDetector 产生），
   单独使用时请确保传入正确的掩码。
4. 训练时只需调用 TotalJointLoss，它会自动组合所有子损失。
"""


# =============================================================================
# 1. L1 损失（像素级重建损失）
#
# 这个损失在解决什么问题？
#   逐像素对比修复图和原图的差异，让网络在像素层面尽量贴近真实照片。
#   这是最基础的损失——如果连像素都对不上，修复肯定不对。
#   但光靠它不够，因为人眼不是逐像素看图的。
# =============================================================================
class L1Loss(nn.Module):
    def __init__(self):
        super(L1Loss, self).__init__()
        self.loss = nn.L1Loss()

    def forward(self, restored, target):
        return self.loss(restored, target)


# =============================================================================
# 2. 掩码加权 L1 损失
#
# 这个损失在解决什么问题？
#   基础 L1 对每个像素一视同仁，但老照片中大部分区域是正常的，
#   我们更关心"退化区域修得怎么样"。
#   所以用软掩码加权：退化越严重的地方（掩码值越大），惩罚越重，
#   让网络把精力集中在修复划痕、霉斑这些退化区域上，而不是浪费在正常区域。
# =============================================================================
class MaskedL1Loss(nn.Module):
    def __init__(self):
        super(MaskedL1Loss, self).__init__()

    def forward(self, restored, target, soft_mask):
        # 计算逐像素 L1 误差
        pixel_loss = torch.abs(restored - target)
        # 用软掩码加权：退化区域（掩码值大）损失更大，正常区域几乎不受惩罚
        weighted_loss = pixel_loss * soft_mask
        return torch.mean(weighted_loss)


# =============================================================================
# 3. 感知损失（Perceptual Loss / VGG 特征损失）
#
# 这个损失在解决什么问题？
#   L1 损失追求像素完全一致，但人眼不是这么看图的。
#   比如把整张图平移 1 个像素，L1 会认为差别很大，但人眼几乎看不出区别。
#   感知损失用 VGG16（一个训练好的图像分类网络）来提取"语义特征"，
#   然后对比修复图和原图的语义特征是否一致。
#   这样优化出来的结果，人眼看起来会更真实、更自然。
# =============================================================================
class PerceptualLoss(nn.Module):
    def __init__(self, device='cuda'):
        super(PerceptualLoss, self).__init__()
        # 加载预训练 VGG16 的前 23 层（到 conv4_3），提取中间层语义特征
        try:
            vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        except AttributeError:
            # 兼容旧版 torchvision（< 0.13）
            vgg = models.vgg16(pretrained=True).features
        self.slice = nn.Sequential(*list(vgg)[:23]).eval().to(device)

        # 冻结 VGG 参数——它只是个"特征提取工具"，不参与训练
        for param in self.slice.parameters():
            param.requires_grad = False

        self.l1 = nn.L1Loss()

    def forward(self, restored, target):
        # 分别提取修复图和原图的 VGG 特征
        feat_restored = self.slice(restored)
        feat_target = self.slice(target)
        # 对比两者的语义特征差异
        return self.l1(feat_restored, feat_target)


# =============================================================================
# 4. 纹理一致性损失（Texture Consistency Loss）
#
# 这个损失在解决什么问题？
#   修复退化区域时，如果只追求像素接近，修复出来的区域容易变模糊或出现突兀的色块。
#   纹理一致性损失用 Gram 矩阵来衡量"纹理风格"：
#   Gram 矩阵记录的是特征图之间的相关性——哪些纹理经常一起出现。
#   如果修复区域的 Gram 矩阵和原图不一致，说明纹理风格变了（比如布料变平滑了）。
#   通过最小化这个差异，保证修复区域的纹理和周围保持一致，既不模糊也不突兀。
# =============================================================================
class TextureConsistencyLoss(nn.Module):
    def __init__(self, device='cuda'):
        super(TextureConsistencyLoss, self).__init__()
        # 用 VGG16 前 15 层（较浅层）提取纹理特征，浅层对纹理细节更敏感
        try:
            vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        except AttributeError:
            vgg = models.vgg16(pretrained=True).features
        self.texture_encoder = nn.Sequential(*list(vgg)[:15]).eval().to(device)

        # 同样冻结参数，只做特征提取
        for param in self.texture_encoder.parameters():
            param.requires_grad = False

    def gram_matrix(self, x):
        """
        计算 Gram 矩阵——用特征图之间的相关性来表示纹理风格。
        具体做法：把每个特征图展平成向量，算它们两两之间的内积。
        """
        (b, ch, h, w) = x.size()
        features = x.view(b, ch, h * w)          # 每个特征图展平
        features_t = features.transpose(1, 2)     # 转置
        gram = features.bmm(features_t) / (ch * h * w)  # 矩阵乘法 → 归一化
        return gram

    def forward(self, restored, target):
        # 分别提取修复图和原图的纹理特征
        feat_restore = self.texture_encoder(restored)
        feat_gt = self.texture_encoder(target)

        # 计算各自的 Gram 矩阵
        gram_restore = self.gram_matrix(feat_restore)
        gram_gt = self.gram_matrix(feat_gt)

        # 对比两者 Gram 矩阵的差异，差异越小说明纹理风格越一致
        return torch.mean(torch.abs(gram_restore - gram_gt))


# =============================================================================
# 5. 总联合损失（Total Joint Loss）
#
# 这个损失在解决什么问题？
#   单一损失无法同时满足"像素准确 + 退化区域重点修复 + 看着自然 + 纹理一致"。
#   所以把上面所有损失按权重加权求和，一次反向传播同时优化多个目标。
#   网络会在训练中自动平衡这几个目标，找到最佳折中。
# =============================================================================
class TotalJointLoss(nn.Module):
    def __init__(self, device='cuda'):
        super(TotalJointLoss, self).__init__()
        self.l1 = L1Loss()
        self.masked_l1 = MaskedL1Loss()
        self.perceptual = PerceptualLoss(device)
        self.texture = TextureConsistencyLoss(device)

        # 损失权重（可根据训练效果微调）
        self.w_l1 = 1.0         # 基础像素损失
        self.w_masked = 2.0     # 退化区域重点修复（权重较高，因为这是核心目标）
        self.w_perceptual = 0.5 # 感知自然度
        self.w_texture = 0.1    # 纹理一致性（权重较低，辅助作用）

    def forward(self, restored, target, soft_mask):
        # 分别计算各项损失
        loss_l1   = self.w_l1 * self.l1(restored, target)
        loss_mask = self.w_masked * self.masked_l1(restored, target, soft_mask)
        loss_per  = self.w_perceptual * self.perceptual(restored, target)
        loss_tex  = self.w_texture * self.texture(restored, target)

        # 加权求和，得到最终损失
        total_loss = loss_l1 + loss_mask + loss_per + loss_tex

        # 同时返回各分项的数值，方便训练时监控
        return total_loss, {
            "L1": loss_l1.item(),
            "MaskedL1": loss_mask.item(),
            "Perceptual": loss_per.item(),
            "Texture": loss_tex.item()
        }


# =============================================================================
# 测试代码（直接运行：python loss_functions.py）
# =============================================================================
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loss_fn = TotalJointLoss(device)

    # 模拟输入：修复图、目标图、软掩码
    restored  = torch.randn(1, 3, 512, 512).to(device)
    target    = torch.randn(1, 3, 512, 512).to(device)
    soft_mask = torch.randn(1, 1, 512, 512).to(device).sigmoid()

    total_loss, loss_dict = loss_fn(restored, target, soft_mask)

    print("✅ 总联合损失计算成功！")
    print(f"总损失: {total_loss.item():.4f}")
    print("各分项损失:", loss_dict)
