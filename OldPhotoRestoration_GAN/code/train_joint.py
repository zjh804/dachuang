# 文件名：train_joint.py
# 项目：面向公安历史档案照片的双阶段联合修复网络 - 训练主脚本
# 功能：实现退化检测网络 + 修复网络的端到端联合训练
# 核心：支持公安复合退化数据训练、软掩码监督、多损失联合优化
# 依赖：PyTorch、torchvision、OpenCV、numpy、detection_net.py、joint_restorer.py、loss_functions.py
# 运行环境：Python 3.8+ / PyTorch 1.9+ / CUDA可选（推荐GPU训练）

import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

# 导入自定义模块（必须与本文件同目录）
from detection_net import UNetDetector
from joint_restorer import JointRestorationNet, SimpleRestorer
from loss_functions import TotalJointLoss

# -----------------------------------------------------------------------------
# 全局训练配置（可根据电脑配置/项目需求修改）
# -----------------------------------------------------------------------------
class TrainConfig:
    # 基础路径配置
    ROOT_DIR = r"E:\OldPhotoRestoration_GAN"          # 项目根目录
    TRAIN_DATA_DIR = os.path.join(ROOT_DIR, "data", "inputs_processed")  # 训练数据路径
    SAVE_MODEL_PATH = os.path.join(ROOT_DIR, "weights", "joint_model.pth")  # 模型保存路径
    
    # 训练超参数
    BATCH_SIZE = 1                                    # 批次大小（小显存设1）
    EPOCHS = 50                                       # 训练轮数
    LEARNING_RATE = 1e-4                              # 学习率
    IMAGE_SIZE = 512                                  # 输入图像尺寸
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # 训练设备

# -----------------------------------------------------------------------------
# 自定义数据集类：加载公安老照片数据
# 功能：读取预处理后的图像，适配训练流程
# -----------------------------------------------------------------------------
class OldPhotoDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        # 筛选所有图片文件
        self.img_list = [f for f in os.listdir(data_dir) 
                        if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        # 读取图像
        img_path = os.path.join(self.data_dir, self.img_list[idx])
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (TrainConfig.IMAGE_SIZE, TrainConfig.IMAGE_SIZE))

        # 数据预处理
        if self.transform:
            img = self.transform(img)
        
        # 训练数据：输入=退化图像，标签=清晰图像（简易配对）
        # 正式训练可替换为 退化图+真实清晰图 配对数据
        degraded_img = img
        target_img = img
        return degraded_img, target_img

# -----------------------------------------------------------------------------
# 单轮训练函数
# -----------------------------------------------------------------------------
def train_one_epoch(model, loss_fn, optimizer, dataloader, epoch, device):
    model.train()  # 开启训练模式
    total_loss = 0.0
    pbar = tqdm(dataloader, desc=f"训练轮次 {epoch+1}/{TrainConfig.EPOCHS}")

    for degraded, target in pbar:
        # 数据搬运到GPU/CPU
        degraded = degraded.to(device)
        target = target.to(device)

        # 梯度清零
        optimizer.zero_grad()

        # 前向传播：得到修复图像 + 软掩码
        restored_img, soft_mask = model(degraded)

        # 计算总联合损失
        loss, loss_dict = loss_fn(restored_img, target, soft_mask)

        # 反向传播 + 参数更新
        loss.backward()
        optimizer.step()

        # 累计损失
        total_loss += loss.item()
        # 进度条显示实时损失
        pbar.set_postfix({
            "总损失": f"{loss.item():.4f}",
            "纹理损失": f"{loss_dict['Texture']:.4f}"
        })

    # 计算本轮平均损失
    avg_loss = total_loss / len(dataloader)
    return avg_loss

# -----------------------------------------------------------------------------
# 完整训练主函数
# -----------------------------------------------------------------------------
def run_train():
    # 0. 打印训练信息
    print("="*60)
    print(f"🚀 双阶段联合修复网络训练启动")
    print(f"🖥️  训练设备: {TrainConfig.DEVICE}")
    print(f"📂 训练数据路径: {TrainConfig.TRAIN_DATA_DIR}")
    print(f"💾 模型保存路径: {TrainConfig.SAVE_MODEL_PATH}")
    print("="*60)

    # 1. 数据预处理与加载
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # 初始化数据集 + 加载器
    dataset = OldPhotoDataset(TrainConfig.TRAIN_DATA_DIR, transform)
    dataloader = DataLoader(
        dataset, 
        batch_size=TrainConfig.BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    # 2. 初始化模型
    # 修复主干（可替换为Real-ESRGAN/GFPGAN）
    restorer_backbone = SimpleRestorer().to(TrainConfig.DEVICE)
    # 双阶段联合网络
    model = JointRestorationNet(restorer_backbone).to(TrainConfig.DEVICE)

    # 3. 初始化损失函数 + 优化器
    loss_fn = TotalJointLoss(TrainConfig.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=TrainConfig.LEARNING_RATE)

    # 4. 开始训练循环
    best_loss = float('inf')
    for epoch in range(TrainConfig.EPOCHS):
        # 单轮训练
        avg_loss = train_one_epoch(model, loss_fn, optimizer, dataloader, epoch, TrainConfig.DEVICE)
        
        # 打印轮次结果
        print(f"\n✅ 轮次 {epoch+1} 完成 | 平均损失: {avg_loss:.4f}")

        # 保存最优模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), TrainConfig.SAVE_MODEL_PATH)
            print(f"💾 已保存最优模型 | 最低损失: {best_loss:.4f}")

    print("\n🎉 训练全部完成！最优模型已保存至 weights 文件夹")

# -----------------------------------------------------------------------------
# 程序入口
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # 检查训练数据文件夹是否存在
    if not os.path.exists(TrainConfig.TRAIN_DATA_DIR):
        os.makedirs(TrainConfig.TRAIN_DATA_DIR, exist_ok=True)
        print(f"❌ 请将预处理后的照片放入: {TrainConfig.TRAIN_DATA_DIR}")
    else:
        # 启动训练
        run_train()

# ============================= 注意事项 =============================
# 1. 路径配置：必须将 ROOT_DIR 修改为你自己的项目根目录
# 2. 依赖文件：本文件必须与 detection_net.py、joint_restorer.py、loss_functions.py 同目录
# 3. 训练数据：运行前必须执行 00_preprocess_inputs.py 生成 inputs_processed 数据
# 4. 显存优化：显卡显存不足时，将 BATCH_SIZE=1，IMAGE_SIZE=256
# 5. 模型替换：SimpleRestorer 仅用于测试，正式训练可替换为 Real-ESRGAN/GFPGAN
# 6. 权重保存：训练好的 joint_model.pth 自动保存在 weights 文件夹，可直接用于推理
# 7. 损失函数：自动包含立项书核心的纹理一致性损失、掩码加权损失
# 8. 适配场景：专门针对公安老照片（印章/折痕/划痕/油污）的联合训练优化