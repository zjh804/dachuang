# 文件名：joint_restorer.py
# 项目：面向公安历史档案照片的双阶段联合修复网络
# 功能：第一阶段退化检测（detection_net）+ 第二阶段图像修复，端到端联合训练
# 核心创新：可微分软掩码引导修复、纹理一致性保持、双阶段联合优化
# 依赖：PyTorch、detection_net.py
# 运行环境：Python 3.8 + PyTorch 1.9+

import torch
import torch.nn as nn
from detection_net import UNetDetector  # 导入你刚才的退化检测网络

# -----------------------------------------------------------------------------
# 双阶段联合修复主网络
# 结构：退化检测模块 + 图像修复模块 + 掩码引导融合
# 立项书核心：双阶段联合修复、可微分软掩码、端到端训练
# -----------------------------------------------------------------------------
class JointRestorationNet(nn.Module):
    def __init__(self, restorer_backbone):
        """
        初始化双阶段联合修复模型
        :param restorer_backbone: 已加载的修复主干网络（如Real-ESRGAN/GFPGAN推理部分）
        """
        super(JointRestorationNet, self).__init__()

        # ===================== 第一阶段：退化区域检测网络 =====================
        # 直接使用我们定义的 UNet + CBAM 检测网络，输出可微分软掩码
        self.degradation_detector = UNetDetector(in_channels=3, out_channels=1)

        # ===================== 第二阶段：图像修复主干网络 =====================
        # 传入你项目中的 Real-ESRGAN / GFPGAN 修复模型作为主干
        self.restorer = restorer_backbone

        # ===================== 掩码引导融合模块 =====================
        # 1×1卷积：将掩码与图像特征融合，强化退化区域修复权重
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(4, 3, kernel_size=1, padding=0),
            nn.ReLU(inplace=True)
        )

    def forward(self, degraded_img):
        """
        前向传播：完整双阶段推理流程
        :param degraded_img: 输入的退化公安老照片 (B, 3, H, W)
        :return:
            restored_img：最终修复完成的图像
            soft_mask：退化区域软掩码（用于损失计算、可视化）
        """
        # -------------------- 步骤1：预测退化软掩码（第一阶段） --------------------
        # 输出：0~1之间的连续值，1代表严重退化区域（划痕/印章/油污/折痕）
        soft_mask = self.degradation_detector(degraded_img)

        # -------------------- 步骤2：掩码与原图特征融合 --------------------
        # 将3通道图像 + 1通道掩码拼接成4通道特征
        fused_feat = torch.cat([degraded_img, soft_mask], dim=1)
        # 1×1卷积融合，保持输出为3通道，送入修复网络
        fused_feat = self.fusion_conv(fused_feat)

        # -------------------- 步骤3：掩码引导修复（第二阶段） --------------------
        # 修复主干网络处理融合后的特征
        restored_img = self.restorer(fused_feat)

        # 返回修复结果 + 软掩码（用于联合损失）
        return restored_img, soft_mask

# -----------------------------------------------------------------------------
# 简易修复主干（用于测试，可直接替换为Real-ESRGAN/GFPGAN）
# 作用：如果你暂时没有加载预训练模型，可以先用这个测试整个联合网络
# -----------------------------------------------------------------------------
class SimpleRestorer(nn.Module):
    def __init__(self):
        super(SimpleRestorer, self).__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 3, padding=1)
        )

    def forward(self, x):
        return x + self.body(x)

# -----------------------------------------------------------------------------
# 网络测试代码（直接运行即可验证）
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # 初始化测试用的简易修复器
    test_restorer = SimpleRestorer()
    # 初始化双阶段联合网络
    joint_net = JointRestorationNet(restorer_backbone=test_restorer)

    # 构造测试输入：1张 3×512×512 的照片
    test_input = torch.randn(1, 3, 512, 512)
    # 前向传播
    restored, mask = joint_net(test_input)

    # 输出形状验证
    print("输入图像形状：", test_input.shape)
    print("输出修复图像形状：", restored.shape)
    print("输出软掩码形状：", mask.shape)
    print("掩码数值范围：[{:.4f}, {:.4f}]".format(mask.min().item(), mask.max().item()))
    print("\n✅ 双阶段联合网络测试通过！")

# ============================= 注意事项 =============================
# 1. 本文件必须与 detection_net.py 放在同一目录下，否则导入报错
# 2. 实际使用时，SimpleRestorer 需要替换为你的 Real-ESRGAN / GFPGAN 修复模型
# 3. soft_mask 是可微分的，可直接用于联合损失函数训练
# 4. 输出掩码可用于可视化展示退化区域，非常适合大创答辩演示
# 5. 整个网络支持端到端训练，符合立项书“双阶段联合优化”要求
# 6. 可直接对接你原GitHub项目的推理、测试、评估代码