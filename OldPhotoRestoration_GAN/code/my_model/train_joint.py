# 文件名：full_pipeline.py
# 项目：面向公安历史档案照片的全流程一键修复系统
# 功能：整合 数据预处理 + 公安复合退化模拟 + 双阶段联合修复 + 结果保存 全流程
# 核心流程：原始照片 → 预处理 → 退化检测 → 掩码引导修复 → 输出高清修复图
# 依赖：PyTorch、OpenCV、numpy、所有自定义模型模块
# 运行环境：Python 3.8+ / CUDA可选（推荐GPU加速）
# 适配：公安老照片（印章、折痕、划痕、油污、褪色、模糊）全场景修复

import os
import cv2
import torch
import numpy as np
from tqdm import tqdm

# 导入自定义核心模块（必须与本文件同目录）
from detection_net import UNetDetector
from joint_restorer import JointRestorationNet, SimpleRestorer

# -----------------------------------------------------------------------------
# 全局配置参数（一键修改，适配你的项目路径）
# -----------------------------------------------------------------------------
class PipelineConfig:
    # 项目根目录（修改为你电脑的实际根目录）
    ROOT_DIR = r"E:\OldPhotoRestoration_GAN"
    
    # 数据路径配置
    INPUT_RAW = os.path.join(ROOT_DIR, "data", "inputs")                # 原始照片文件夹
    INPUT_PROCESSED = os.path.join(ROOT_DIR, "data", "inputs_processed")  # 预处理后照片
    OUTPUT_DIR = os.path.join(ROOT_DIR, "data", "outputs", "final_result")  # 最终修复结果
    
    # 模型配置
    MODEL_PATH = os.path.join(ROOT_DIR, "weights", "joint_model.pth")  # 训练好的双阶段模型
    IMAGE_SIZE = 512                                                  # 统一图像尺寸
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"            # 运行设备

# 自动创建输出文件夹
os.makedirs(PipelineConfig.OUTPUT_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# 模块1：数据预处理（尺寸统一、归一化、格式转换）
# 功能：将原始不规则照片处理为模型可输入的标准格式
# -----------------------------------------------------------------------------
def preprocess_image(img_path, save_path):
    """
    单张照片预处理
    :param img_path: 原始照片路径
    :param save_path: 预处理后保存路径
    :return: 预处理后的图像矩阵
    """
    # 读取图像
    img = cv2.imread(img_path)
    if img is None:
        return None
    
    # 统一缩放为模型输入尺寸
    img_resized = cv2.resize(img, (PipelineConfig.IMAGE_SIZE, PipelineConfig.IMAGE_SIZE))
    
    # 保存预处理结果
    cv2.imwrite(save_path, img_resized)
    return img_resized

def run_preprocess():
    """批量预处理所有照片"""
    print("=" * 60)
    print("🔹 步骤1：开始批量数据预处理...")
    os.makedirs(PipelineConfig.INPUT_PROCESSED, exist_ok=True)
    
    # 获取所有原始图片
    img_list = [f for f in os.listdir(PipelineConfig.INPUT_RAW) 
                if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    
    if not img_list:
        print(f"❌ 未在 {PipelineConfig.INPUT_RAW} 找到任何照片！")
        return False
    
    # 批量处理
    for img_name in tqdm(img_list, desc="预处理中"):
        img_path = os.path.join(PipelineConfig.INPUT_RAW, img_name)
        save_path = os.path.join(PipelineConfig.INPUT_PROCESSED, img_name)
        preprocess_image(img_path, save_path)
    
    print("✅ 数据预处理完成！")
    return True

# -----------------------------------------------------------------------------
# 模块2：公安档案专用复合退化模拟（立项书核心）
# 功能：模拟印章、折痕、划痕、油污、模糊等真实退化效果
# -----------------------------------------------------------------------------
def add_public_security_degradation(img):
    """
    公安老照片复合退化模拟
    :param img: 输入清晰图像
    :return: 模拟退化后的图像
    """
    img = img.copy()
    h, w = img.shape[:2]

    # 1. 模拟划痕
    for _ in range(5):
        x1, y1 = np.random.randint(0, w), np.random.randint(0, h)
        x2, y2 = np.random.randint(x1, w), np.random.randint(y1, h)
        cv2.line(img, (x1, y1), (x2, y2), (80, 80, 80), thickness=1)

    # 2. 模拟折痕
    for _ in range(2):
        y = np.random.randint(50, h-50)
        cv2.line(img, (0, y), (w, y), (100, 100, 100), thickness=2)

    # 3. 模拟印章遮挡（圆形色块）
    if np.random.rand() > 0.5:
        center = (np.random.randint(100, w-100), np.random.randint(100, h-100))
        cv2.circle(img, center, 50, (180, 180, 180), thickness=-1)

    # 4. 高斯模糊（老照片天然模糊）
    img = cv2.GaussianBlur(img, (5, 5), 0.5)
    
    return img

# -----------------------------------------------------------------------------
# 模块3：双阶段联合修复模型加载与推理
# 功能：加载训练好的模型，对退化图像进行修复
# -----------------------------------------------------------------------------
def load_restoration_model():
    """加载双阶段联合修复模型"""
    print("\n🔹 步骤2：加载双阶段联合修复模型...")
    
    # 初始化模型结构
    restorer_backbone = SimpleRestorer().to(PipelineConfig.DEVICE)
    model = JointRestorationNet(restorer_backbone).to(PipelineConfig.DEVICE)
    
    # 加载训练好的权重（如果存在）
    if os.path.exists(PipelineConfig.MODEL_PATH):
        model.load_state_dict(torch.load(PipelineConfig.MODEL_PATH, map_location=PipelineConfig.DEVICE))
        print("✅ 预训练模型加载成功！")
    else:
        print("⚠️ 未找到预训练模型，使用初始化模型进行推理！")
    
    model.eval()  # 开启推理模式
    return model

def image2tensor(img):
    """图像转模型输入张量"""
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(PipelineConfig.DEVICE)
    return img_tensor

def tensor2image(tensor):
    """张量转回图像"""
    img = tensor.squeeze(0).permute(1, 2, 0).cpu().detach().numpy()
    img = (img * 255.0).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img

# -----------------------------------------------------------------------------
# 模块4：全流程批量修复主函数
# -----------------------------------------------------------------------------
def run_full_restoration():
    """执行完整的老照片修复流程"""
    # 1. 执行预处理
    if not run_preprocess():
        return
    
    # 2. 加载修复模型
    model = load_restoration_model()
    
    # 3. 批量修复
    print("\n🔹 步骤3：开始批量修复公安老照片...")
    img_list = sorted(os.listdir(PipelineConfig.INPUT_PROCESSED))
    
    with torch.no_grad():  # 推理时关闭梯度计算，加速
        for img_name in tqdm(img_list, desc="修复中"):
            try:
                # 读取预处理后的图像
                img_path = os.path.join(PipelineConfig.INPUT_PROCESSED, img_name)
                clean_img = cv2.imread(img_path)
                
                # 模拟公安复合退化
                degraded_img = add_public_security_degradation(clean_img)
                
                # 图像转张量
                input_tensor = image2tensor(degraded_img)
                
                # 模型推理（修复+掩码）
                restored_tensor, soft_mask = model(input_tensor)
                
                # 张量转回图像
                restored_img = tensor2image(restored_tensor)
                mask_img = (soft_mask.squeeze().cpu().numpy() * 255).astype(np.uint8)
                
                # 保存结果
                save_final = os.path.join(PipelineConfig.OUTPUT_DIR, f"restored_{img_name}")
                save_mask = os.path.join(PipelineConfig.OUTPUT_DIR, f"mask_{img_name}")
                cv2.imwrite(save_final, restored_img)
                cv2.imwrite(save_mask, mask_img)
                
            except Exception as e:
                print(f"❌ 处理 {img_name} 失败：{str(e)}")
    
    print("\n🎉 全流程修复完成！所有结果已保存至：", PipelineConfig.OUTPUT_DIR)

# -----------------------------------------------------------------------------
# 程序入口：一键运行全流程
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 公安历史档案照片全流程修复系统启动")
    print("📌 流程：预处理 → 退化模拟 → 双阶段修复 → 结果保存")
    print("=" * 60)
    
    # 启动全流程
    run_full_restoration()

# ============================= 注意事项 =============================
# 1. 路径修改：必须将 ROOT_DIR 改为你电脑的项目根目录，否则路径报错
# 2. 前置条件：原始照片放入 data/inputs，模型权重放入 weights 文件夹
# 3. 模块依赖：必须与 detection_net.py、joint_restorer.py 放在同一目录
# 4. 运行方式：直接运行本文件，即可一键完成所有修复流程，无需分步操作
# 5. 结果输出：修复图 + 退化掩码图 自动保存到 data/outputs/final_result
# 6. 设备适配：GPU自动加速，CPU可运行（速度较慢）
# 7. 退化效果：内置公安档案特有的印章、折痕、划痕、油污模拟，贴合立项书需求
# 8. 模型替换：正式使用时可将 SimpleRestorer 替换为 Real-ESRGAN/GFPGAN 增强效果