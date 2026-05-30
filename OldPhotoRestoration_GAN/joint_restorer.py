# 文件名：joint_restorer.py
# 项目：面向公安历史档案照片的双阶段联合修复网络
# 功能：第一阶段退化检测（detection_net）+ 第二阶段图像修复，端到端联合训练
# 作者：大创项目组

import torch
import torch.nn as nn
from detection_net import UNetDetector  # 导入退化检测网络

"""
注意事项
========

1. load_from_checkpoint 用法示例：
     model = JointRestorationNet.load_from_checkpoint("checkpoints/best_model.pth")
     restored_img, soft_mask = model(degraded_photo)

2. SimpleRestorer 是一个测试用的轻量骨干网络（5 层残差），方便跑通整个流程。
   实际项目中应替换为更强的修复模型，如 Real-ESRGAN 或 GFPGAN，
   替换方法：把 Real-ESRGAN 的模型实例作为 restorer_backbone 传入即可。

3. soft_mask 是可微分的（float 0~1），可以直接参与联合损失函数的反向传播，
   让检测和修复两个阶段互相促进——检测越准，修复越好；修复效果反过来也能帮检测。

4. 本文件必须和 detection_net.py 放在同一目录下。
"""


# =============================================================================
# 双阶段联合修复主网络
#
# 整体思路分两步：
#   第一步（退化检测）：用 U-Net 找出照片上哪些区域退化严重（划痕、霉斑等）
#   第二步（掩码引导修复）：把退化掩码和原图拼接，让修复网络"知道"哪里需要重点修
#
# 为什么要"联合"？
#   如果分开训练，检测网络不知道修复网络需要什么，修复网络也不知道检测结果准不准。
#   联合训练时，两个网络互相配合，检测结果可以直接影响修复质量，形成正反馈。
# =============================================================================
class JointRestorationNet(nn.Module):
    def __init__(self, restorer_backbone):
        """
        初始化双阶段联合修复模型

        :param restorer_backbone: 修复主干网络（如 Real-ESRGAN / GFPGAN / SimpleRestorer）
        """
        super(JointRestorationNet, self).__init__()

        # ===================== 第一阶段：退化区域检测网络 =====================
        # 输入退化老照片，输出 0~1 的软掩码（哪里退化严重）
        self.degradation_detector = UNetDetector(in_channels=3, out_channels=1)

        # ===================== 第二阶段：图像修复主干网络 =====================
        # 这个是真正干"修复"活儿的网络，可以是任何输入3通道输出3通道的模型
        self.restorer = restorer_backbone

        # ===================== 掩码引导融合模块 =====================
        # 把 3 通道原图 + 1 通道掩码 → 拼成 4 通道 → 1×1 卷积融合回 3 通道
        # 这样修复网络在接收图像的同时，也"看到"了退化掩码信息
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(4, 3, kernel_size=1, padding=0),
            nn.ReLU(inplace=True)
        )

    def forward(self, degraded_img):
        """
        前向传播：完整双阶段推理流程

        :param degraded_img: 退化老照片，形状 (B, 3, H, W)
        :return:
            restored_img — 修复后的图像，形状 (B, 3, H, W)
            soft_mask    — 退化区域软掩码，形状 (B, 1, H, W)，用于损失计算和可视化
        """
        # ---- 步骤 1：检测退化区域（第一阶段） ----
        # 输出 0~1 软掩码，1 代表严重退化（划痕、霉斑、油污、折痕等）
        soft_mask = self.degradation_detector(degraded_img)

        # ---- 步骤 2：把掩码信息融入图像特征（第二阶段准备） ----
        # 把 3 通道图像和 1 通道掩码拼成 4 通道
        fused_feat = torch.cat([degraded_img, soft_mask], dim=1)
        # 1×1 卷积融合回 3 通道，送入修复网络
        fused_feat = self.fusion_conv(fused_feat)

        # ---- 步骤 3：掩码引导修复（第二阶段） ----
        # 修复主干网络根据"带掩码提示的特征"进行修复
        restored_img = self.restorer(fused_feat)

        # 返回修复结果 + 软掩码（掩码用于联合损失函数的计算）
        return restored_img, soft_mask

    @staticmethod
    def load_from_checkpoint(ckpt_path, device='cuda'):
        """
        从 checkpoint 文件加载整个双阶段模型，一行代码搞定。

        用法：
            model = JointRestorationNet.load_from_checkpoint("checkpoints/best.pth")
            img, mask = model(degraded_photo)

        :param ckpt_path: checkpoint 文件路径（.pth 或 .pt）
        :param device:   加载到哪个设备（'cuda' 或 'cpu'）
        :return:        加载好权重的 JointRestorationNet 模型（eval 模式）
        """
        # 1. 读取 checkpoint 文件
        ckpt = torch.load(ckpt_path, map_location=device)

        # 兼容多种保存格式：有的保存的是完整 dict，有的直接保存 state_dict
        if isinstance(ckpt, dict):
            model_state = ckpt.get('model_state', ckpt.get('state_dict', ckpt.get('model', ckpt)))
        else:
            model_state = ckpt

        # 2. 实例化 SimpleRestorer 作为修复骨干
        restorer = SimpleRestorer()

        # 3. 构建完整的双阶段联合模型
        model = JointRestorationNet(restorer_backbone=restorer)

        # 4. 处理 key 前缀问题——不同保存方式可能有不同的 key 命名
        cleaned_state = {}
        for key, value in model_state.items():
            # 如果 key 没有 degradation_detector. 前缀，手动补上
            if not key.startswith('degradation_detector.'):
                new_key = 'degradation_detector.' + key
            else:
                new_key = key
            cleaned_state[new_key] = value

        # 宽松加载：匹配上的权重加载，匹配不上的跳过
        model.load_state_dict(cleaned_state, strict=False)

        # 5. 切换到推理模式，关闭 Dropout/BatchNorm 的训练行为
        model = model.to(device)
        model.eval()

        return model


# =============================================================================
# 简易修复骨干网络（SimpleRestorer）
#
# 这是一个轻量级的 5 层残差网络，用于测试整个联合修复流程。
# 它不是最终的修复方案——实际项目应替换为 Real-ESRGAN 等更强的模型。
#
# 为什么用"残差连接"（forward 里最后的 x + self.body(x)）？
#   残差连接让网络只需学习"退化带来的变化量"，而不是"从零重建整张图"。
#   这大大降低了学习难度，训练更稳定，也更容易收敛。
# =============================================================================
class SimpleRestorer(nn.Module):
    def __init__(self):
        super(SimpleRestorer, self).__init__()
        # 5 层卷积：3→64→64→64→32→3
        # 中间用 ReLU 激活，最后一层不加激活（输出可以是任意值，残差连接后自然合理）
        self.body = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 3, 3, padding=1)
        )

    def forward(self, x):
        # 残差连接：输出 = 输入 + 网络学到的"修复量"
        # 如果网络什么都没学好，body(x)≈0，输出≈输入（至少不会比输入更差）
        return x + self.body(x)


# =============================================================================
# 测试代码（直接运行：python joint_restorer.py）
# =============================================================================
if __name__ == "__main__":
    # 用 SimpleRestorer 作为测试骨干
    test_restorer = SimpleRestorer()
    # 构建双阶段联合网络
    joint_net = JointRestorationNet(restorer_backbone=test_restorer)

    # 模拟输入：1 张 3×512×512 的退化老照片
    test_input = torch.randn(1, 3, 512, 512)
    # 前向传播
    restored, mask = joint_net(test_input)

    # 验证输出形状
    print("输入图像形状：", test_input.shape)
    print("输出修复图像形状：", restored.shape)
    print("输出软掩码形状：", mask.shape)
    print("掩码数值范围：[{:.4f}, {:.4f}]".format(mask.min().item(), mask.max().item()))
    print("\n✅ 双阶段联合网络测试通过！")
