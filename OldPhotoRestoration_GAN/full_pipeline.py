r"""
文件名：full_pipeline.py
项目：面向公安历史档案照片的双阶段联合修复网络 - 推理主脚本
功能：
  - 支持联合模型（JointRestorationNet）端到端推理：一张退化图进去，一张修复图出来
  - 如果联合模型加载失败，自动 fallback 到 OpenCV 传统管道（掩码引导 → Caffe 上色 → 锐化）
  - 提供 add_public_security_degradation() 供训练时生成模拟退化数据（shared module）
依赖：PyTorch、OpenCV、numpy、detection_net.py（UNetDetector）、joint_restorer.py（可选）
运行环境：Python 3.8+ / PyTorch 1.9+ / CUDA 可选（推理时 CPU 也能跑，只是慢）

⚠️ 注意事项
========================
1. 权重文件位置：默认从 E:\OldPhotoRestoration_GAN\weights\joint_model.pth 加载
   - 联合模型和检测器共用同一个权重文件（joint_model.pth）
   - 加载检测器时会自动去掉 "degradation_detector." 前缀

2. Caffe 上色模型依赖（仅 OpenCV fallback 管道需要）：
   - colorization_deploy_v2.prototxt  → 网络结构定义
   - colorization_release_v2.caffemodel → 训练好的权重
   - pts_in_hull.npy → 色彩聚类中心点
   以上三个文件都放在 E:\OldPhotoRestoration_GAN\weights\ 目录下
   如果联合模型能正常加载，这三个文件不会被用到

3. 联合模型 vs OpenCV fallback 的区别：
   - 联合模型：端到端推理，一张退化图直接输出修复图，效果好、速度快
   - OpenCV fallback：先检测退化区域 → 掩码引导融合 → Caffe 自动上色 → OpenCV 锐化，效果一般但不需要训练好的联合模型

4. 输入输出路径在 PipelineConfig 中配置，按需修改即可
"""

import os
import cv2
import torch
import numpy as np
from tqdm import tqdm

import random

# 先单独导入 basicsr，避免循环依赖问题
try:
    import basicsr
    from basicsr.utils import scandir
except Exception as e:
    print(f"basicsr 导入提示: {e}")

# 导入退化检测网络（UNetDetector）
from detection_net import UNetDetector

# =============================================================================
# 全局配置 —— 所有路径都在这里改
# =============================================================================
class PipelineConfig:
    ROOT_DIR        = r"E:\OldPhotoRestoration_GAN"       # 项目根目录
    INPUT_RAW       = os.path.join(ROOT_DIR, "data", "real_inputs")         # 待修复的原始照片
    OUTPUT_DIR      = os.path.join(ROOT_DIR, "data", "outputs", "final_result")  # 修复结果保存目录
    DETECTOR_WEIGHT = os.path.join(ROOT_DIR, "weights", "joint_model.pth")   # 联合模型/检测器权重
    COLOR_PROTO     = os.path.join(ROOT_DIR, "weights", "colorization_deploy_v2.prototxt")   # Caffe 上色模型结构
    COLOR_MODEL     = os.path.join(ROOT_DIR, "weights", "colorization_release_v2.caffemodel") # Caffe 上色模型权重
    COLOR_PTS       = os.path.join(ROOT_DIR, "weights", "pts_in_hull.npy")   # 色彩聚类中心点
    IMAGE_SIZE      = 512    # 推理时统一缩放到这个尺寸（联合模型的输入要求）
    DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"  # 有 GPU 用 GPU，没有用 CPU

os.makedirs(PipelineConfig.OUTPUT_DIR, exist_ok=True)

# =============================================================================
# 工具函数
# =============================================================================

def image2tensor(img):
    """
    把 OpenCV 读进来的 BGR 图像转成 PyTorch 张量

    步骤：BGR → RGB → 归一化到 [0,1] → CHW 格式 → 归一化到 [-1,1] → 加 batch 维度

    为什么归一化到 [-1, 1]？
    因为 JointRestorationNet 内部的 SimpleRestorer 输出范围就是 [-1, 1]，
    输入输出保持一致，避免数值范围不匹配导致颜色异常。
    """
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float()
    tensor = (tensor - 0.5) / 0.5   # [0,1] → [-1,1]
    return tensor.unsqueeze(0).to(PipelineConfig.DEVICE)


def colorize_image(img_bgr):
    """
    用 Caffe 预训练模型给黑白/褪色照片自动上色
    输入 BGR 图像，输出上色后的 BGR 图像
    如果上色失败，返回原图（不会崩溃）
    """
    try:
        net = cv2.dnn.readNetFromCaffe(PipelineConfig.COLOR_PROTO, PipelineConfig.COLOR_MODEL)
        pts = np.load(PipelineConfig.COLOR_PTS).transpose().reshape(2, 313, 1, 1)
        net.getLayer(net.getLayerId("class8_ab")).blobs = [pts.astype("float32")]
        net.getLayer(net.getLayerId("conv8_313_rh")).blobs = [np.full([1,313], 2.606, "float32")]

        scaled = img_bgr.astype("float32") / 255.0
        lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)
        L = cv2.resize(lab[:,:,0], (224,224)) - 50
        net.setInput(cv2.dnn.blobFromImage(L))
        ab = net.forward()[0].transpose((1,2,0))
        ab = cv2.resize(ab, (img_bgr.shape[1], img_bgr.shape[0]))
        colorized = cv2.merge([lab[:,:,0], ab])
        colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
        return np.clip(colorized * 255, 0, 255).astype("uint8")
    except Exception as e:
        print(f"上色失败: {e}")
        return img_bgr


def simple_enhance(img_bgr):
    """用 OpenCV 做简单的锐化 + 去噪，替代第三方模型"""
    denoised = cv2.GaussianBlur(img_bgr, (3,3), 0)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
    sharpened = cv2.filter2D(denoised, -1, kernel)
    return cv2.convertScaleAbs(sharpened, alpha=1.2, beta=10)


# =============================================================================
# 权重加载辅助函数
# =============================================================================

def _strip_prefix(state_dict, prefix):
    """
    去掉 state_dict 中 key 的前缀

    为什么需要这个？
    训练时，检测器是 JointRestorationNet 的子模块，保存时 key 会带前缀
    比如 "degradation_detector.conv1.weight"。
    但单独加载 UNetDetector 时，它的 key 是 "conv1.weight"，没有前缀。
    所以需要去掉 "degradation_detector." 这个前缀才能匹配上。
    """
    new_dict = {}
    for k, v in state_dict.items():
        if k.startswith(prefix):
            new_dict[k[len(prefix):]] = v
        else:
            new_dict[k] = v
    return new_dict


# =============================================================================
# 加载检测模型（仅检测退化区域，不做修复）
# =============================================================================
def load_detector():
    print("=" * 60)
    print("🚀 加载 【你的检测模型 + 上色 + 增强】")

    detector = UNetDetector().to(PipelineConfig.DEVICE)
    if os.path.exists(PipelineConfig.DETECTOR_WEIGHT):
        # 加载流程：读 checkpoint → 取 model_state → 去前缀 → 加载到 UNetDetector
        ckpt = torch.load(PipelineConfig.DETECTOR_WEIGHT, map_location=PipelineConfig.DEVICE)
        state_dict = ckpt.get("model_state", ckpt)          # 新格式用 model_state，旧格式直接就是 state_dict
        state_dict = _strip_prefix(state_dict, "degradation_detector.")  # 去掉联合模型的子模块前缀
        detector.load_state_dict(state_dict, strict=True)
        detector.eval()
        print("✅ 你的退化检测模型 加载成功")
    else:
        print(f"⚠️ 未找到权重文件: {PipelineConfig.DETECTOR_WEIGHT}，使用随机初始化")

    print("=" * 60)
    return detector


# =============================================================================
# 加载双阶段联合修复模型（检测 + 修复，端到端）
# =============================================================================
def load_joint_model(weight_path, device):
    """
    加载完整的 JointRestorationNet（检测 + 修复 端到端模型）

    加载流程：读 checkpoint → 取 model_state → 加载到 JointRestorationNet

    如果加载失败（比如文件不存在、模型结构不匹配），返回 None。
    返回 None 时，推理函数 safe_restoration 会自动 fallback 到 OpenCV 管道。
    """
    try:
        from joint_restorer import JointRestorationNet, SimpleRestorer
        checkpoint = torch.load(weight_path, map_location=device)
        state_dict = checkpoint.get("model_state", checkpoint)

        restorer = SimpleRestorer()
        model = JointRestorationNet(restorer_backbone=restorer)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        print("✅ 双阶段联合修复模型加载成功")
        return model
    except Exception as e:
        print(f"⚠️ 联合模型加载失败: {e}")
        return None


# =============================================================================
# 安全版修复函数（核心推理入口）
# =============================================================================
def safe_restoration(img_path, detector, joint_model=None):
    """
    对单张照片进行修复，优先用联合模型，失败则自动降级到 OpenCV 管道

    推理流程：
    1. 读原图 → 缩放到 512×512（联合模型要求固定输入尺寸）
    2. 优先用联合模型：image2tensor → model → 反归一化 [-1,1]→[0,255] → 还原原始尺寸
    3. 如果联合模型不可用或推理失败 → fallback：
       a. 用检测器生成退化掩码 → 掩码引导融合
       b. Caffe 自动上色
       c. OpenCV 锐化增强
    4. 无论哪种方式，最终都会还原到原图尺寸
    """
    # 第一步：读原图并统一缩放
    raw = cv2.imread(img_path)
    h, w = raw.shape[:2]
    img = cv2.resize(raw, (PipelineConfig.IMAGE_SIZE, PipelineConfig.IMAGE_SIZE))

    # 第二步：优先尝试联合模型（端到端，效果最好）
    if joint_model is not None:
        try:
            with torch.no_grad():
                tensor_input = image2tensor(img)
                restored_tensor, mask = joint_model(tensor_input)
                # 反归一化：[-1,1] → [0,1] → [0,255] uint8
                restored = restored_tensor.squeeze().cpu().clamp(-1, 1).add(1).div(2).mul(255).byte()
                restored = restored.permute(1, 2, 0).numpy()
                # 模型输出是 RGB，转回 BGR 给 OpenCV 用
                restored_bgr = cv2.cvtColor(restored, cv2.COLOR_RGB2BGR)
                return cv2.resize(restored_bgr, (w, h))
        except Exception as e:
            print(f"联合模型推理失败: {e}，回退到 OpenCV 管道")

    # 第三步：Fallback —— OpenCV 传统管道
    # 3a. 用检测器生成退化掩码，引导图像融合
    guided = img.copy()
    if detector is not None:
        try:
            with torch.no_grad():
                output = detector(image2tensor(img))
                if isinstance(output, tuple):
                    _, mask = output
                else:
                    mask = output
                mask = (mask.squeeze().cpu().numpy() * 255).astype("uint8")
                mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                # 掩码区域加权叠加，让退化区域被掩盖
                guided = cv2.addWeighted(img, 1, mask3, 0.2, 0)
        except Exception as e:
            print(f"掩码引导失败: {e}")
            pass

    # 3b. Caffe 自动上色
    colored = colorize_image(guided)

    # 3c. OpenCV 锐化增强
    enhanced = simple_enhance(colored)

    # 第四步：还原到原始尺寸
    restored = cv2.resize(enhanced, (w, h))
    return restored


# =============================================================================
# 批量运行：遍历输入目录，逐张修复并保存
# =============================================================================
def run_all():
    detector = load_detector()
    joint_model = load_joint_model(PipelineConfig.DETECTOR_WEIGHT, PipelineConfig.DEVICE)

    imgs = [f for f in os.listdir(PipelineConfig.INPUT_RAW) if f.lower().endswith(('jpg','png','jpeg'))]

    for fname in tqdm(imgs, desc="🔥 安全修复中"):
        try:
            img_path = os.path.join(PipelineConfig.INPUT_RAW, fname)
            out = safe_restoration(img_path, detector, joint_model)
            save_path = os.path.join(PipelineConfig.OUTPUT_DIR, f"final_{fname}")
            cv2.imwrite(save_path, out)
        except Exception as e:
            print(f"❌ 失败 {fname}: {e}")

    print(f"\n🎉 全部完成！结果在：{PipelineConfig.OUTPUT_DIR}")


# =============================================================================
# 公安复合退化模拟器（shared module —— train_joint.py 会导入这个函数）
# =============================================================================
def add_public_security_degradation(clean_bgr):
    """
    面向公安历史档案照片的复合退化模拟器
    包含 6 类典型退化：印章遮挡、折痕、划痕、霉斑、油污、泛黄褪色

    📌 这是 shared module，被 train_joint.py 导入使用，请勿删除或改名。

    参数：
        clean_bgr: 干净的 BGR 图像（numpy 数组）
    返回：
        模拟退化后的 BGR 图像（不会修改原图）
    """
    img = clean_bgr.copy()
    h, w = img.shape[:2]

    # -------------------------- 1. 随机印章/钢印遮挡 --------------------------
    # 模拟公安档案上常见的红色公章
    if random.random() > 0.3:
        # 印章位置：随机放在画面上半部分（符合档案盖章习惯）
        cx, cy = random.randint(w//4, 3*w//4), random.randint(h//4, h//2)
        radius = random.randint(25, 60)  # 印章大小
        # 模拟红色印章（半透明叠加）
        stamp = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.circle(stamp, (cx, cy), radius, (0, 0, 200), -1)
        # 模拟印章边缘模糊 + 不透明度（真实印章不是纯色实心圆）
        stamp = cv2.GaussianBlur(stamp, (5,5), 0)
        img = cv2.addWeighted(img, 0.85, stamp, 0.15, 0)

    # -------------------------- 2. 折痕/压痕 --------------------------
    # 模拟纸张被折叠后留下的折线
    if random.random() > 0.4:
        for _ in range(random.randint(1, 3)):
            x1, y1 = random.randint(0, w//3), random.randint(0, h)
            x2, y2 = random.randint(2*w//3, w), random.randint(0, h)
            # 深色压痕（比划痕更宽、更淡）
            cv2.line(img, (x1, y1), (x2, y2), (40, 40, 40), random.randint(2, 4))
            # 模拟折痕两侧轻微褪色（纸张折弯处颜色会变淡）
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.line(mask, (x1, y1), (x2, y2), 255, random.randint(8, 12))
            img = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)

    # -------------------------- 3. 随机划痕/撕裂 --------------------------
    # 模拟纸张表面被硬物划过的细线痕迹
    if random.random() > 0.3:
        for _ in range(random.randint(3, 8)):
            x1, y1 = random.randint(0, w), random.randint(0, h)
            x2, y2 = random.randint(0, w), random.randint(0, h)
            # 划痕为细黑线，有轻微抖动（手划的不会是完美直线）
            pts = np.array([
                [x1, y1],
                [x1 + random.randint(-5,5), (y1+y2)//2 + random.randint(-5,5)],
                [x2, y2]
            ], np.int32).reshape((-1,1,2))
            cv2.polylines(img, [pts], False, (60, 60, 60), 1)

    # -------------------------- 4. 霉斑/水渍/锈迹 --------------------------
    # 模拟档案长期存放受潮后出现的斑点
    if random.random() > 0.2:
        for _ in range(random.randint(5, 15)):
            cx, cy = random.randint(0, w), random.randint(0, h)
            r = random.randint(3, 12)
            # 霉斑为深褐色，边缘模糊
            cv2.circle(img, (cx, cy), r, (20, 20, 30), -1)
            # 部分霉斑带水渍晕染（受潮扩散效果）
            if random.random() > 0.7:
                cv2.circle(img, (cx, cy), r+5, (30, 30, 40), -1)

    # -------------------------- 5. 油污/指纹/污渍 --------------------------
    # 模拟手指触摸留下的油渍
    if random.random() > 0.5:
        for _ in range(random.randint(1, 3)):
            cx, cy = random.randint(0, w), random.randint(0, h)
            # 生成不规则多边形模拟油污形状
            pts = []
            for _ in range(8):
                angle = random.uniform(0, 2*np.pi)
                dist = random.randint(10, 30)
                pts.append((int(cx + dist*np.cos(angle)), int(cy + dist*np.sin(angle))))
            pts = np.array(pts, np.int32).reshape((-1,1,2))
            cv2.fillPoly(img, [pts], (50, 50, 50))

    # -------------------------- 6. 泛黄/褪色/对比度下降 --------------------------
    # 模拟老照片随时间推移的颜色变化
    if random.random() > 0.2:
        # 1. 对比度下降（照片年代久远后层次感变差）
        img = cv2.convertScaleAbs(img, alpha=0.85, beta=10)
        # 2. 泛黄（红通道增强，蓝通道减弱 —— 纸张氧化变色）
        b, g, r = cv2.split(img)
        r = cv2.add(r, 15)
        g = cv2.add(g, 5)
        b = cv2.subtract(b, 10)
        img = cv2.merge((b, g, r))
        # 3. 整体轻微模糊（模拟老照片失焦/多次复印导致的模糊）
        if random.random() > 0.7:
            img = cv2.GaussianBlur(img, (3,3), 0.5)

    return img


# =============================================================================
# 程序入口
# =============================================================================
if __name__ == "__main__":
    run_all()
