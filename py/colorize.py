import cv2
import torch
import numpy as np
from PIL import Image
import requests
import os

# 下载预训练模型（自动下载，只需要一次）
MODEL_URL = "https://github.com/advimman/lama/releases/download/v1.0/big-lama.pt"
MODEL_PATH = "big-lama.pt"

if not os.path.exists(MODEL_PATH):
    print("正在下载 LaMa 预训练模型...")
    response = requests.get(MODEL_URL, stream=True)
    with open(MODEL_PATH, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    print("下载完成！")

# 加载模型
device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.jit.load(MODEL_PATH, map_location=device)
model.eval()

def remove_scratches(input_path, mask_path, output_path):
    """
    :param input_path: 老照片路径
    :param mask_path: 划痕/指纹的掩码（黑色背景，白色标记划痕）
    :param output_path: 修复后的照片路径
    """
    # 读取图片和掩码
    img = cv2.imread(input_path)
    mask = cv2.imread(mask_path, 0)

    # 预处理
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    mask_tensor = torch.from_numpy(mask).unsqueeze(0).float() / 255.0

    # 归一化
    img_tensor = (img_tensor - 0.5) / 0.5
    mask_tensor = (mask_tensor > 0.5).float()

    # 模型推理
    with torch.no_grad():
        output = model(img_tensor.unsqueeze(0).to(device), mask_tensor.unsqueeze(0).to(device))
        output = output * 0.5 + 0.5
        output = output.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy() * 255

    # 保存结果
    cv2.imwrite(output_path, cv2.cvtColor(output.astype(np.uint8), cv2.COLOR_RGB2BGR))
    print(f"✅ 划痕去除完成！已保存到 {output_path}")

# ---------------------- 使用方法 ----------------------
# 1. 用画图工具打开你的老照片，用白色画笔把划痕/指纹标出来，保存为 mask.jpg
# 2. 运行下面的代码
remove_scratches("final.png", "final2.png", "photo_without_scratch.jpg")