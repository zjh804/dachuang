# 文件名：loss_functions.py
# 项目：面向公安历史档案照片的双阶段联合修复网络 - 损失函数模块
# 功能：实现立项书核心创新点：纹理一致性损失、感知损失、掩码加权L1损失
# 作用：用于双阶段联合网络端到端训练，保证修复后纹理自然、细节清晰、边缘平滑
# 依赖：PyTorch、torchvision
# 运行环境：Python 3.8 + PyTorch 1.9+

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# -----------------------------------------------------------------------------
# 1. 基础L1损失（像素级重建损失）
# 功能：让修复图像在像素上逼近真实图像
# -----------------------------------------------------------------------------
class L1Loss(nn.Module):
    def __init__(self):
        super(L1Loss, self).__init__()
        self.loss = nn.L1Loss()

    def forward(self, restored, target):
        return self.loss(restored, target)

# -----------------------------------------------------------------------------
# 2. 掩码加权L1损失（立项书：重点优化退化区域）
# 功能：给退化区域（软掩码大的地方）更高的损失权重
# -----------------------------------------------------------------------------
class MaskedL1Loss(nn.Module):
    def __init__(self):
        super(MaskedL1Loss, self).__init__()

    def forward(self, restored, target, soft_mask):
        # 计算逐像素L1误差
        pixel_loss = torch.abs(restored - target)
        # 用软掩码加权：退化区域损失更大
        weighted_loss = pixel_loss * soft_mask  # 软掩码 0~1，自动加权
        return torch.mean(weighted_loss)

# -----------------------------------------------------------------------------
# 3. 感知损失（VGG特征损失）
# 功能：让修复图像语义更真实
# -----------------------------------------------------------------------------
class PerceptualLoss(nn.Module):
    def __init__(self, device='cuda'):
        super(PerceptualLoss, self).__init__()
        # 加载预训练VGG16，提取浅层特征
        vgg = models.vgg16(pretrained=True).features
        self.slice = nn.Sequential(*list(vgg)[:23]).eval().to(device)

        # 冻结VGG参数，不参与训练
        for param in self.slice.parameters():
            param.requires_grad = False

        self.l1 = nn.L1Loss()

    def forward(self, restored, target):
        feat_restored = self.slice(restored)
        feat_target = self.slice(target)
        return self.l1(feat_restored, feat_target)

# -----------------------------------------------------------------------------
# 4. 纹理一致性损失（★立项书核心创新损失★）
# 功能：保证修复区域纹理自然、不模糊、不突兀，与背景保持一致
# -----------------------------------------------------------------------------
class TextureConsistencyLoss(nn.Module):
    def __init__(self, device='cuda'):
        super(TextureConsistencyLoss, self).__init__()
        # 使用VGG浅层特征计算纹理一致性
        vgg = models.vgg16(pretrained=True).features
        self.texture_encoder = nn.Sequential(*list(vgg)[:15]).eval().to(device)

        for param in self.texture_encoder.parameters():
            param.requires_grad = False

    def gram_matrix(self, x):
        """
        计算Gram矩阵：用于表示图像纹理特征
        """
        (b, ch, h, w) = x.size()
        features = x.view(b, ch, h * w)
        features_t = features.transpose(1, 2)
        gram = features.bmm(features_t) / (ch * h * w)
        return gram

    def forward(self, restored, target):
        # 提取纹理特征
        feat_restore = self.texture_encoder(restored)
        feat_gt = self.texture_encoder(target)

        # 计算Gram矩阵差异
        gram_restore = self.gram_matrix(feat_restore)
        gram_gt = self.gram_matrix(feat_gt)

        # 纹理一致性损失 = Gram矩阵L1误差
        return torch.mean(torch.abs(gram_restore - gram_gt))

# -----------------------------------------------------------------------------
# 5. 总联合损失（★最终训练使用的总损失★）
# 功能：融合所有损失，加权求和，用于端到端训练
# -----------------------------------------------------------------------------
class TotalJointLoss(nn.Module):
    def __init__(self, device='cuda'):
        super(TotalJointLoss, self).__init__()
        self.l1 = L1Loss()
        self.masked_l1 = MaskedL1Loss()
        self.perceptual = PerceptualLoss(device)
        self.texture = TextureConsistencyLoss(device)

        # 损失权重（可根据训练效果微调）
        self.w_l1 = 1.0
        self.w_masked = 5.0
        self.w_perceptual = 0.2
        self.w_texture = 0.1

    def forward(self, restored, target, soft_mask):
        loss_l1 = self.w_l1 * self.l1(restored, target)
        loss_mask = self.w_masked * self.masked_l1(restored, target, soft_mask)
        loss_per = self.w_perceptual * self.perceptual(restored, target)
        loss_tex = self.w_texture * self.texture(restored, target)

        # 总损失
        total_loss = loss_l1 + loss_mask + loss_per + loss_tex

        return total_loss, {
            "L1": loss_l1.item(),
            "MaskedL1": loss_mask.item(),
            "Perceptual": loss_per.item(),
            "Texture": loss_tex.item()
        }

# -----------------------------------------------------------------------------
# 测试代码（直接运行验证）
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loss_fn = TotalJointLoss(device)

    # 模拟输入
    restored = torch.randn(1, 3, 512, 512).to(device)
    target = torch.randn(1, 3, 512, 512).to(device)
    soft_mask = torch.randn(1, 1, 512, 512).to(device).sigmoid()

    total_loss, loss_dict = loss_fn(restored, target, soft_mask)

    print("✅ 总联合损失计算成功！")
    print(f"总损失: {total_loss.item():.4f}")
    print("各分项损失:", loss_dict)

# ============================= 注意事项 =============================
# 1. 本文件可直接用于 joint_restorer.py 的双阶段网络训练
# 2. TextureConsistencyLoss 是立项书核心创新，必须保留
# 3. MaskedL1Loss 让网络重点修复退化区域，效果提升明显
# 4. 训练时只需要调用 TotalJointLoss 即可，自动整合所有损失
# 5. 权重 w_l1、w_masked 等可根据实际训练效果微调
# 6. VGG 模型第一次运行会自动下载，无需手动处理
# 7. 完全适配公安老照片：印章、折痕、划痕、油污、褪色修复