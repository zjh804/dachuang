r"""
文件名：train_joint.py
项目：面向公安历史档案照片的双阶段联合修复网络 - 训练主脚本
功能：实现退化检测网络 + 修复网络的端到端联合训练
核心特性：
  - 支持验证集分割（8:2 比例，固定随机种子保证可复现）
  - 学习率调度（CosineAnnealingLR，从大到小平滑下降）
  - 验证损失早停（连续 N 轮 val_loss 不降就停止，防止过拟合）
  - 断点续训（保存 optimizer 状态 + 混合精度 scaler 状态，Ctrl+C 也能恢复）
  - 混合精度训练（AMP，GPU 上用 float16 加速 + float32 保精度）
  - OOM 自动恢复（显存不足时跳过当前 batch 并清理显存，不会崩溃）
  - NaN 检查（损失值异常时自动跳过，防止模型崩溃）
依赖：PyTorch、torchvision、OpenCV、numpy、detection_net.py、joint_restorer.py、loss_functions.py
运行环境：Python 3.8+ / PyTorch 1.9+ / CUDA 可选（推荐 GPU 训练）

⚠️ 注意事项
========================
1. CPU 训练速度很慢：
   - 512×512 图像：约 14 秒/batch，35 轮预计 50+ 小时
   - 建议改成 256×256（在 TrainConfig.IMAGE_SIZE 里改）
   - 有 GPU 的话速度会快很多倍

2. 首次运行会自动下载 VGG 权重：
   - 用于感知损失（perceptual loss），约 528MB
   - 下载后会缓存在 ~/.torch/models/，后续不用重复下载

3. 数据目录要求：
   - 默认路径：E:\\OldPhotoRestoration_GAN\\data\\inputs_processed
   - 里面放干净的老照片（.jpg/.png/.jpeg/.bmp/.tif）
   - 训练时会自动生成退化图作为输入

4. 模型保存路径：
   - E:\\OldPhotoRestoration_GAN\\weights\\joint_model.pth（每轮覆盖）
   - E:\\OldPhotoRestoration_GAN\\weights\\joint_model_best.pth（验证损失最优时保存）

5. checkpoint 不兼容时自动从头训练：
   - 如果你改了网络结构（比如加了/删了层），旧的 checkpoint 加载会失败
   - 这时程序会自动从头训练，不会报错退出，属于正常情况
"""

import os
import sys
import cv2
import torch
import time
import random
import logging
import numpy as np
from datetime import datetime
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import warnings
warnings.filterwarnings('ignore')

# 导入自定义模块（必须与本文件同目录）
try:
    from detection_net import UNetDetector
    from joint_restorer import JointRestorationNet, SimpleRestorer
    from loss_functions import TotalJointLoss
    from full_pipeline import add_public_security_degradation
except ImportError as e:
    raise ImportError(f"导入自定义模块失败，请确保依赖文件在同目录：{e}")


# =============================================================================
# 自定义日志处理器：同时输出到三个地方
# =============================================================================
class TextFileLogger:
    """
    三路日志输出的"文本记录"部分

    日志会同时写到三个地方：
    1. 控制台（终端里实时看到）
    2. .log 文件（带时间戳的详细日志，方便排查问题）
    3. .txt 记录文件（精简版，主要记录训练进度，方便人工快速浏览）

    本类负责第 3 路：.txt 记录文件
    第 1、2 路由 Python 标准 logging 模块的 setup_logger() 处理
    """
    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        # 文件名带时间戳，多次运行不会覆盖
        self.txt_filename = f"train_record_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        self.txt_filepath = os.path.join(log_dir, self.txt_filename)
        self.file_handle = None
        try:
            self.file_handle = open(self.txt_filepath, 'a', encoding='utf-8')
        except Exception as e:
            raise RuntimeError(f"创建日志文件失败：{e}")

    def write(self, message):
        if self.file_handle and message.strip():
            try:
                self.file_handle.write(f"{message}\n")
                self.file_handle.flush()  # 立即写入磁盘，防止断电丢失
            except Exception as e:
                print(f"写入日志文件失败：{e}")

    def close(self):
        if self.file_handle:
            try:
                self.file_handle.close()
            except:
                pass
        self.file_handle = None


# =============================================================================
# 日志配置函数：把三路输出绑定到 Python logging
# =============================================================================
def setup_logger():
    """
    配置日志系统，让每条日志同时输出到：
    1. 控制台 → logging.StreamHandler()
    2. .log 文件 → logging.FileHandler()
    3. .txt 记录 → 自定义 TxtHandler（调用上面的 TextFileLogger）

    返回：(logger, txt_logger) 元组
    """
    log_dir = os.path.join(TrainConfig.ROOT_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    txt_logger = TextFileLogger(log_dir)

    log_filename = f"train_joint_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_filepath = os.path.join(log_dir, log_filename)

    log_format = "%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    # 自定义 Handler：把 logging 的日志转发到 TextFileLogger（即第 3 路）
    class TxtHandler(logging.Handler):
        def emit(self, record):
            try:
                msg = self.format(record)
                txt_logger.write(msg)
            except:
                pass

    # 清除已有的 handler，避免重复输出
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # 绑定三路 handler
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        datefmt=date_format,
        handlers=[
            logging.StreamHandler(),       # 第 1 路：控制台
            logging.FileHandler(log_filepath, encoding="utf-8"),  # 第 2 路：.log 文件
            TxtHandler()                   # 第 3 路：.txt 记录
        ]
    )

    logger = logging.getLogger("OldPhotoRestoration")
    logger.setLevel(logging.DEBUG)
    return logger, txt_logger


# =============================================================================
# 全局训练配置 —— 所有超参数都在这里改
# =============================================================================
class TrainConfig:
    ROOT_DIR = r"E:\OldPhotoRestoration_GAN"                              # 项目根目录
    TRAIN_DATA_DIR = os.path.join(ROOT_DIR, "data", "inputs_processed")    # 训练数据目录（干净照片）
    SAVE_MODEL_PATH = os.path.join(ROOT_DIR, "weights", "joint_model.pth")# 模型保存路径
    BATCH_SIZE = 1                # 每次训练几张图。CPU 训练只能用 1，有 GPU 可以开大到 4 或 8
    EPOCHS = 35                  # 总共训练多少轮（每轮看完所有数据算一轮）
    LEARNING_RATE = 1e-4          # 学习率，控制每步参数更新的大小。太大会震荡，太小会收敛慢
    IMAGE_SIZE = 512               # 训练图像尺寸。512×512 效果好但慢，256×256 快但效果可能差一些
    GRADIENT_CLIP_NORM = 1.0      # 梯度裁剪阈值。防止梯度爆炸，超过这个值就截断
    EARLY_STOPPING_PATIENCE = 10  # 早停耐心值：验证损失连续 N 轮不降就停止训练
    SAVE_EVERY_EPOCH = True       # 是否每轮都保存模型（True = 每轮保存，方便断点续训）

    @staticmethod
    def get_device():
        """
        自动选择训练设备：优先 GPU，显存不够自动降级到 CPU
        GPU 显存 < 8GB 时会自动把 BATCH_SIZE 改成 1、IMAGE_SIZE 改成 256，防止 OOM
        """
        if torch.cuda.is_available():
            try:
                gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
                if gpu_mem < 8:
                    print(f"警告：GPU显存{gpu_mem:.1f}G不足，自动调整参数")
                    TrainConfig.BATCH_SIZE = 1
                    TrainConfig.IMAGE_SIZE = 256
                return "cuda"
            except:
                return "cpu"
        return "cpu"

    DEVICE = get_device()


# =============================================================================
# 数据集类：加载干净照片 + 生成退化图，组成训练对
# =============================================================================
class OldPhotoDataset(Dataset):
    """
    数据加载流程：
    读原图（BGR）→ 居中裁剪成正方形 → 缩放到目标尺寸（512 或 256）
    → 用 add_public_security_degradation 生成退化图 → 返回 (退化图, 原图) 对

    训练时，模型输入退化图、目标输出原图，学习"怎么把退化照片修复好"。

    参数说明：
        data_dir: 照片所在目录
        transform: torchvision 的变换（归一化等）
        logger: 日志记录器
        file_list: 指定要用的文件名列表。传入时只加载列表里的文件，不传则自动扫描目录。
                   这是 split_dataset() 实现训练集/验证集分割的关键。
    """

    def __init__(self, data_dir, transform=None, logger=None, file_list=None):
        self.data_dir = data_dir
        self.transform = transform
        self.logger = logger or logging.getLogger("OldPhotoRestoration")
        self.img_list = []
        if not os.path.exists(data_dir):
            self.logger.error(f"数据目录不存在：{data_dir}")
            raise FileNotFoundError(f"数据目录不存在：{data_dir}")
        try:
            if file_list is not None:
                # 用传入的文件列表，跳过目录扫描（分割后的训练集/验证集就是这样做出来的）
                self.img_list = file_list
            else:
                # 没传 file_list 就扫描整个目录
                self.img_list = [f for f in os.listdir(data_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tif'))]
                # 过滤掉 0 字节的空文件
                valid_imgs = []
                for img_name in self.img_list:
                    img_path = os.path.join(data_dir, img_name)
                    if os.path.getsize(img_path) > 0:
                        valid_imgs.append(img_name)
                self.img_list = valid_imgs
            if len(self.img_list) == 0:
                self.logger.error("数据目录中未找到有效图像文件")
                raise ValueError("数据目录中未找到有效图像文件")
            self.logger.info(f"数据集初始化完成：共加载 {len(self.img_list)} 张有效图像")
        except Exception as e:
            self.logger.error(f"数据集初始化失败：{str(e)}", exc_info=True)
            raise

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        try:
            img_path = os.path.join(self.data_dir, self.img_list[idx])
            clean_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if clean_bgr is None or len(clean_bgr.shape) != 3:
                self.logger.warning(f"读取图像失败或非彩色图像，跳过：{img_path}")
                return self._get_placeholder()
            h, w = clean_bgr.shape[:2]
            if h < 64 or w < 64:
                # 图太小了，训练没意义，跳过
                self.logger.warning(f"图像尺寸过小，跳过：{img_path} ({h}x{w})")
                return self._get_placeholder()

            # 居中裁剪成最大的正方形（避免拉伸变形）
            side = min(h, w)
            top = (h - side) // 2
            left = (w - side) // 2
            clean_bgr = clean_bgr[top:top+side, left:left+side]

            # 缩放到目标尺寸（512 或 256）
            clean_bgr = cv2.resize(clean_bgr, (TrainConfig.IMAGE_SIZE, TrainConfig.IMAGE_SIZE), interpolation=cv2.INTER_LANCZOS4)

            # 生成退化图（印章、折痕、划痕、霉斑、油污、泛黄……随机组合）
            try:
                degraded_bgr = add_public_security_degradation(clean_bgr.copy())
            except Exception as e:
                # 退化生成失败就用原图（不影响训练流程，只是这张图没有退化效果）
                self.logger.warning(f"生成退化图失败，使用原图替代：{img_path}, {e}")
                degraded_bgr = clean_bgr.copy()

            # BGR → RGB（PyTorch 和 torchvision 用 RGB 格式）
            clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
            degraded_rgb = cv2.cvtColor(degraded_bgr, cv2.COLOR_BGR2RGB)

            # 应用 transform（归一化到 [-1, 1]）或者手动转 tensor
            if self.transform:
                degraded = self.transform(degraded_rgb)
                clean = self.transform(clean_rgb)
            else:
                degraded = torch.from_numpy(degraded_rgb).permute(2, 0, 1).float() / 255.0
                clean = torch.from_numpy(clean_rgb).permute(2, 0, 1).float() / 255.0

            self.logger.debug(f"成功加载并处理图像：{self.img_list[idx]} | 尺寸: {degraded.shape}")
            return degraded, clean
        except Exception as e:
            self.logger.error(f"处理图像失败（索引：{idx}）：{str(e)}", exc_info=True)
            return self._get_placeholder()

    def _get_placeholder(self):
        """
        返回一个全零的占位张量，代替正常的 (退化图, 原图) 对

        为什么要这个？
        遇到坏图（读取失败、尺寸太小、退化生成异常等）时，不能直接报错崩溃，
        否则一整轮训练都会中断。返回占位符后，训练循环里会检测到全零并自动跳过。
        """
        placeholder = torch.zeros(3, TrainConfig.IMAGE_SIZE, TrainConfig.IMAGE_SIZE, dtype=torch.float32)
        return placeholder, placeholder


# =============================================================================
# 数据集分割：把所有图片分成训练集和验证集
# =============================================================================
def split_dataset(data_dir, val_ratio=0.2, seed=42):
    """
    按 val_ratio 比例分割数据（默认 80% 训练 + 20% 验证）

    固定随机种子 seed=42，保证每次运行分割结果完全一样，
    这样训练集和验证集的划分是可复现的，不会因为重启程序导致数据泄露。
    """
    all_files = []
    valid_exts = ('.jpg', '.png', '.jpeg', '.bmp', '.tif')
    for f in os.listdir(data_dir):
        if f.lower().endswith(valid_exts):
            fpath = os.path.join(data_dir, f)
            if os.path.getsize(fpath) > 0:
                all_files.append(f)
    # 固定种子，打乱顺序后按比例切分
    random.seed(seed)
    random.shuffle(all_files)
    split_idx = int(len(all_files) * (1 - val_ratio))
    train_files = all_files[:split_idx]
    val_files = all_files[split_idx:]
    return train_files, val_files


# =============================================================================
# 单轮训练函数
# =============================================================================
def train_one_epoch(model, loss_fn, optimizer, dataloader, epoch, device, logger, txt_logger, scaler=None):
    """
    一轮完整的训练流程：
    前向传播（模型预测）→ 计算损失（预测 vs 真实）→ 反向传播（算梯度）
    → 梯度裁剪（防止梯度爆炸）→ 更新参数（优化器走一步）

    特殊机制：
    - 混合精度训练（AMP）：用 float16 加速计算，同时用 float32 保精度
      GPU 训练时自动启用，CPU 时不用（CPU 不支持 AMP）
    - OOM 恢复：显存不足时自动跳过当前 batch 并清理显存，不会崩溃
    - NaN 检查：损失值是 NaN 或无穷大时跳过当前 batch，防止模型被带偏
    """
    model.train()  # 设置为训练模式（启用 Dropout、BatchNorm 会更新统计量）
    total_loss = 0.0
    batch_count = 0
    valid_batches = 0
    epoch_start_time = time.time()
    total_batch = len(dataloader)

    logger.info(f"开始训练轮次 {epoch+1}/{TrainConfig.EPOCHS} | 设备: {device}")
    txt_logger.write(f"\n{'='*50} 训练轮次 {epoch+1}/{TrainConfig.EPOCHS} 开始 {'='*50}")

    for batch_idx, (degraded, target) in enumerate(dataloader):
        try:
            batch_count += 1
            batch_start_time = time.time()

            # 跳过占位符（全零说明这张图加载失败了，见 OldPhotoDataset._get_placeholder）
            if torch.all(degraded == 0):
                continue

            degraded = degraded.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)  # 清零梯度（set_to_none=True 比 =0 更快）

            # 混合精度训练：用 float16 做前向和反向，速度快一倍但精度不掉
            # scaler 负责在 float16 和 float32 之间自动转换
            with torch.cuda.amp.autocast(enabled=scaler is not None):
                restored_img, soft_mask = model(degraded)        # 前向传播：退化图 → 修复图 + 退化掩码
                loss, loss_dict = loss_fn(restored_img, target, soft_mask)  # 计算损失：修复图 vs 原图

            # NaN/Inf 检查：损失值异常说明数值爆炸了，跳过这批数据
            if torch.isnan(loss) or torch.isinf(loss):
                logger.warning(f"批次 {batch_count} 损失异常，跳过")
                continue

            # 反向传播 + 梯度裁剪 + 参数更新（分 AMP 和普通两种路径）
            if scaler is not None:
                # AMP 路径：先放大 loss 防止 float16 下梯度太小，裁剪后再缩小回去
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)  # 把梯度还原到 float32，才能做裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), TrainConfig.GRADIENT_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()  # 更新缩放因子（如果这步 loss 太小就缩小缩放因子）
            else:
                # 普通路径（CPU 或不用 AMP 时走这里）
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), TrainConfig.GRADIENT_CLIP_NORM)
                optimizer.step()

            total_loss += loss.item()
            valid_batches += 1
            batch_time = time.time() - batch_start_time

            # 打印当前批次进度
            progress = (batch_idx + 1) / total_batch * 100
            batch_log = (f"轮次 {epoch+1} 批次 {batch_count}/{total_batch} | 进度 {progress:.1f}% | "
                        f"总损失: {loss.item():.4f} | 纹理损失: {loss_dict.get('Texture', 0):.4f} | 批次耗时: {batch_time:.2f}s")
            print(batch_log)
            txt_logger.write(batch_log)

        except RuntimeError as e:
            if "out of memory" in str(e):
                # OOM 恢复：清理显存后跳过这批数据，训练继续不会中断
                logger.error(f"批次 {batch_count} 显存不足：{e}")
                txt_logger.write(f"[ERROR] 批次 {batch_count} 显存不足，跳过")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            else:
                error_log = f"批次 {batch_count} 训练失败：{str(e)}"
                logger.error(error_log, exc_info=True)
                txt_logger.write(f"[ERROR] {error_log}")
                continue
        except Exception as e:
            error_log = f"批次 {batch_count} 训练失败：{str(e)}"
            logger.error(error_log, exc_info=True)
            txt_logger.write(f"[ERROR] {error_log}")
            continue

    avg_loss = total_loss / valid_batches if valid_batches > 0 else float('inf')
    epoch_time = time.time() - epoch_start_time
    epoch_summary = (f"完成训练轮次 {epoch+1}/{TrainConfig.EPOCHS} | 平均损失: {avg_loss:.4f} | "
                    f"轮次耗时: {epoch_time:.2f}s | 总批次: {batch_count} | 有效批次: {valid_batches}")
    logger.info(epoch_summary)
    txt_logger.write(f"\n【轮次汇总】{epoch_summary}")
    txt_logger.write(f"{'='*50} 训练轮次 {epoch+1}/{TrainConfig.EPOCHS} 结束 {'='*50}\n")
    return avg_loss


# =============================================================================
# 单轮验证函数
# =============================================================================
def validate_one_epoch(model, loss_fn, dataloader, device, logger):
    """
    在验证集上评估模型效果

    和训练的区别：
    - model.eval()：关闭 Dropout，BatchNorm 用已统计的均值/方差（不更新）
    - torch.no_grad()：不计算梯度，省显存且速度快
    - 不调用 optimizer，只算损失值，不更新模型参数

    验证损失用来判断模型在"没见过的数据"上表现好不好，作为早停的依据。
    """
    model.eval()
    total_loss = 0.0
    valid_batches = 0
    with torch.no_grad():
        for degraded, target in dataloader:
            if torch.all(degraded == 0):
                continue
            degraded = degraded.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            # GPU 上也用混合精度，保持和训练时一致的计算环境
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                restored_img, soft_mask = model(degraded)
                loss, loss_dict = loss_fn(restored_img, target, soft_mask)
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            total_loss += loss.item()
            valid_batches += 1
    avg_val_loss = total_loss / valid_batches if valid_batches > 0 else float('inf')
    return avg_val_loss


# =============================================================================
# 训练主函数（最核心的流程控制）
# =============================================================================
def run_train():
    """
    整个训练流程的入口，按顺序执行以下步骤：

    第 1 步：初始化日志系统
    第 2 步：准备数据（分割训练集/验证集 + 创建 DataLoader）
    第 3 步：初始化模型（检测网络 + 修复网络的联合模型）
    第 4 步：初始化损失函数 + 优化器 + 学习率调度器
    第 5 步：加载 checkpoint（支持断点续训）
    第 6 步：训练循环（每轮：训练 → 验证 → 调学习率 → 早停判断 → 保存模型）
    """

    # ------------------------------------------------------------------
    # 第 1 步：初始化日志（三路输出：控制台 + .log + .txt）
    # ------------------------------------------------------------------
    logger, txt_logger = setup_logger()
    train_info = [
        "="*60,
        "🚀 双阶段联合修复网络训练启动",
        f"🖥️  训练设备: {TrainConfig.DEVICE}",
        f"📂 训练数据路径: {TrainConfig.TRAIN_DATA_DIR}",
        f"💾 模型保存路径: {TrainConfig.SAVE_MODEL_PATH}",
        f"⚙️  训练超参数 | 批次大小: {TrainConfig.BATCH_SIZE} | 轮数: {TrainConfig.EPOCHS} | 学习率: {TrainConfig.LEARNING_RATE} | 图像尺寸: {TrainConfig.IMAGE_SIZE}",
        f"📏 梯度裁剪阈值: {TrainConfig.GRADIENT_CLIP_NORM} | 早停耐心值: {TrainConfig.EARLY_STOPPING_PATIENCE}",
        "="*60
    ]
    for info in train_info:
        logger.info(info)
        txt_logger.write(info)

    # 打印 GPU 信息（如果是 CPU 就给个提醒）
    if TrainConfig.DEVICE == "cuda":
        try:
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            cuda_info = f"✅ CUDA可用 | GPU: {gpu_name} | 显存: {gpu_mem:.1f}G"
            logger.info(cuda_info)
            txt_logger.write(cuda_info)
        except Exception as e:
            cuda_info = f"✅ CUDA可用但获取信息失败：{e}"
            logger.info(cuda_info)
            txt_logger.write(cuda_info)
    else:
        cuda_warning = "⚠️ CUDA不可用，使用CPU训练（训练速度会显著变慢）"
        logger.warning(cuda_warning)
        txt_logger.write(f"[WARNING] {cuda_warning}")

    # ------------------------------------------------------------------
    # 第 2 步：准备数据 —— 分割 + 两个 DataLoader
    # ------------------------------------------------------------------
    try:
        # 图像预处理：转 tensor + 归一化到 [-1, 1]
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        logger.info("✅ 数据预处理管道初始化完成")
        txt_logger.write("✅ 数据预处理管道初始化完成")

        # 8:2 分割：80% 训练集，20% 验证集
        train_files, val_files = split_dataset(TrainConfig.TRAIN_DATA_DIR, val_ratio=0.2, seed=42)
        logger.info(f"数据集分割完成 | 训练集: {len(train_files)} | 验证集: {len(val_files)}")
        txt_logger.write(f"数据集分割完成 | 训练集: {len(train_files)} | 验证集: {len(val_files)}")

        # 分别创建训练集和验证集的 Dataset
        train_dataset = OldPhotoDataset(TrainConfig.TRAIN_DATA_DIR, transform, logger, file_list=train_files)
        val_dataset = OldPhotoDataset(TrainConfig.TRAIN_DATA_DIR, transform, logger, file_list=val_files)

        # DataLoader 配置：CPU 时单线程、不锁页；GPU 时多线程、锁页加速数据传输
        num_workers = 0 if TrainConfig.DEVICE == "cpu" else min(4, os.cpu_count() // 2)
        train_loader = DataLoader(
            train_dataset, batch_size=TrainConfig.BATCH_SIZE, shuffle=True,
            num_workers=num_workers, pin_memory=(TrainConfig.DEVICE=="cuda"), drop_last=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=TrainConfig.BATCH_SIZE, shuffle=False,
            num_workers=num_workers, pin_memory=(TrainConfig.DEVICE=="cuda"), drop_last=False
        )
        data_info = f"✅ 数据加载器初始化完成 | 训练集: {len(train_dataset)} ({len(train_loader)} batches) | 验证集: {len(val_dataset)} ({len(val_loader)} batches) | 工作线程数: {num_workers}"
        logger.info(data_info)
        txt_logger.write(data_info)
    except Exception as e:
        error_log = f"❌ 数据加载失败：{str(e)}"
        logger.error(error_log, exc_info=True)
        txt_logger.write(f"[ERROR] {error_log}")
        txt_logger.close()
        raise

    # ------------------------------------------------------------------
    # 第 3 步：初始化模型
    # ------------------------------------------------------------------
    try:
        # SimpleRestorer 是修复网络的骨干，JointRestorationNet 把检测 + 修复打包在一起
        restorer_backbone = SimpleRestorer().to(TrainConfig.DEVICE)
        model = JointRestorationNet(restorer_backbone).to(TrainConfig.DEVICE)

        # GPU 上启用混合精度训练（AMP）
        scaler = None
        if TrainConfig.DEVICE == "cuda":
            try:
                scaler = torch.cuda.amp.GradScaler()
                logger.info("✅ 启用混合精度训练")
                txt_logger.write("✅ 启用混合精度训练")
            except Exception as e:
                logger.warning(f"⚠️ 不支持混合精度训练，使用常规训练：{e}")
                txt_logger.write(f"[WARNING] 不支持混合精度训练：{e}")

        logger.info("✅ 模型初始化完成")
        txt_logger.write("✅ 模型初始化完成")
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        param_info = f"📊 模型参数统计 | 总参数: {total_params/1e6:.2f}M | 可训练参数: {trainable_params/1e6:.2f}M"
        logger.info(param_info)
        txt_logger.write(param_info)
    except Exception as e:
        error_log = f"❌ 模型初始化失败：{str(e)}"
        logger.error(error_log, exc_info=True)
        txt_logger.write(f"[ERROR] {error_log}")
        txt_logger.close()
        raise

    # ------------------------------------------------------------------
    # 第 4 步：损失函数 + 优化器 + 学习率调度器
    # ------------------------------------------------------------------
    try:
        # TotalJointLoss：多种损失加权求和（内容损失 + 感知损失 + 纹理损失 + 掩码损失……）
        loss_fn = TotalJointLoss(TrainConfig.DEVICE)

        # Adam 优化器：自适应学习率，适合大多数训练场景
        optimizer = torch.optim.Adam(model.parameters(), lr=TrainConfig.LEARNING_RATE,
                                     betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-5)

        # CosineAnnealingLR：学习率从大到小平滑下降
        # 效果：训练初期学习率高（快速探索），末期学习率低（精细调整），比固定学习率更容易收敛
        # eta_min=1e-6 是学习率下限，不会降到 0
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TrainConfig.EPOCHS, eta_min=1e-6)

        logger.info("✅ 损失函数、优化器和学习率调度器初始化完成")
        txt_logger.write("✅ 损失函数、优化器和学习率调度器初始化完成")
    except Exception as e:
        error_log = f"❌ 损失函数/优化器初始化失败：{str(e)}"
        logger.error(error_log, exc_info=True)
        txt_logger.write(f"[ERROR] {error_log}")
        txt_logger.close()
        raise

    # ------------------------------------------------------------------
    # 第 5 步：加载 checkpoint（断点续训）
    # ------------------------------------------------------------------
    ckpt_path = TrainConfig.SAVE_MODEL_PATH
    ckpt_dir = os.path.dirname(ckpt_path)
    os.makedirs(ckpt_dir, exist_ok=True)
    start_epoch = 0
    best_loss = float('inf')
    early_stop_counter = 0

    try:
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=TrainConfig.DEVICE, weights_only=True)
            if isinstance(ckpt, dict) and 'model_state' in ckpt:
                # 新格式 checkpoint：包含模型权重、优化器状态、训练进度等
                model.load_state_dict(ckpt['model_state'])
                if 'optim_state' in ckpt and ckpt['optim_state'] is not None:
                    try:
                        # 恢复优化器状态（学习率、动量等），这样续训时学习率不会重置
                        optimizer.load_state_dict(ckpt['optim_state'])
                        if scaler is not None and 'scaler_state' in ckpt:
                            # 恢复 AMP scaler 状态（缩放因子等）
                            scaler.load_state_dict(ckpt['scaler_state'])
                    except Exception as e:
                        logger.warning(f"加载优化器状态失败：{e}，将使用新的优化器参数")
                start_epoch = ckpt.get('epoch', 0) + 1   # 从下一轮继续
                best_loss = ckpt.get('best_loss', best_loss)
                early_stop_counter = ckpt.get('early_stop_counter', 0)
                ckpt_info = f"🔁 从 checkpoint 恢复：epoch={start_epoch}, best_loss={best_loss:.4f}, early_stop_counter={early_stop_counter}"
                logger.info(ckpt_info)
                txt_logger.write(ckpt_info)
            else:
                # 旧格式 checkpoint：只有模型权重，没有训练进度信息
                model.load_state_dict(ckpt)
                ckpt_warning = "⚠️ 检测到旧版 checkpoint（仅包含 state_dict），已加载模型权重但无法恢复 optimizer/epoch。"
                logger.warning(ckpt_warning)
                txt_logger.write(f"[WARNING] {ckpt_warning}")
        else:
            # 没有现成的 checkpoint，从头开始训练
            ckpt_info = "📌 未检测到现有checkpoint，从头开始训练"
            logger.info(ckpt_info)
            txt_logger.write(ckpt_info)
    except Exception as e:
        # checkpoint 结构不匹配是正常情况（比如改了网络结构后），自动从头训练
        logger.warning(f"⚠️ 加载 checkpoint 失败（可能是模型架构变更导致），将从随机初始化开始训练")
        logger.debug(f"  原因: {e}")
        txt_logger.write(f"[WARNING] 加载 checkpoint 失败，从头开始训练: {e}")

    # ------------------------------------------------------------------
    # 第 6 步：训练循环
    # ------------------------------------------------------------------
    # 每轮：训练 → 验证 → 调学习率 → 早停判断 → 保存模型
    # 用 val_loss（而不是 train_loss）做早停，因为 train_loss 会一直下降，
    # 但 val_loss 上升才说明模型在过拟合（死记硬背训练数据，泛化能力变差）
    total_train_start_time = time.time()
    try:
        for epoch in range(start_epoch, TrainConfig.EPOCHS):
            # 早停检查：如果连续 EARLY_STOPPING_PATIENCE 轮 val_loss 没有改善，提前结束训练
            if early_stop_counter >= TrainConfig.EARLY_STOPPING_PATIENCE:
                logger.info(f"🛑 早停触发：连续 {TrainConfig.EARLY_STOPPING_PATIENCE} 轮损失未改善")
                txt_logger.write(f"🛑 早停触发：连续 {TrainConfig.EARLY_STOPPING_PATIENCE} 轮损失未改善")
                break

            # 6a. 训练一个 epoch
            avg_loss = train_one_epoch(model, loss_fn, optimizer, train_loader, epoch, TrainConfig.DEVICE, logger, txt_logger, scaler)

            # 6b. 在验证集上评估
            avg_val_loss = validate_one_epoch(model, loss_fn, val_loader, TrainConfig.DEVICE, logger)

            # 6c. 调整学习率（CosineAnnealingLR 会自动把学习率往下降）
            scheduler.step()

            # 记录当前轮次的损失和学习率
            val_info = f"📊 轮次 {epoch+1} | train_loss: {avg_loss:.4f} | val_loss: {avg_val_loss:.4f} | lr: {scheduler.get_last_lr()[0]:.6f}"
            logger.info(val_info)
            txt_logger.write(val_info)

            # 6d. 用 val_loss 判断是否为最优模型、是否需要早停
            if avg_val_loss < best_loss and not torch.isinf(avg_val_loss):
                best_loss = avg_val_loss
                early_stop_counter = 0  # 重置早停计数器
                best_loss_info = f"🎯 新的最优验证损失：{best_loss:.4f} (train: {avg_loss:.4f})"
                logger.info(best_loss_info)
                txt_logger.write(best_loss_info)
            else:
                early_stop_counter += 1
                logger.info(f"⚠️ 验证损失未改善，早停计数器：{early_stop_counter}/{TrainConfig.EARLY_STOPPING_PATIENCE}")
                txt_logger.write(f"⚠️ 验证损失未改善，早停计数器：{early_stop_counter}/{TrainConfig.EARLY_STOPPING_PATIENCE}")

            # 6e. 保存模型（每轮都保存 + 最优时额外保存一份 _best.pth）
            if TrainConfig.SAVE_EVERY_EPOCH:
                try:
                    save_dict = {
                        'epoch': epoch,
                        'model_state': model.state_dict(),
                        'optim_state': optimizer.state_dict(),  # 保存优化器状态，支持断点续训
                        'best_loss': best_loss,
                        'val_loss': avg_val_loss,
                        'early_stop_counter': early_stop_counter,
                        'config': {'batch_size': TrainConfig.BATCH_SIZE, 'image_size': TrainConfig.IMAGE_SIZE, 'lr': TrainConfig.LEARNING_RATE}
                    }
                    if scaler is not None:
                        save_dict['scaler_state'] = scaler.state_dict()  # 保存 AMP scaler 状态
                    torch.save(save_dict, ckpt_path)
                    # 如果这轮验证损失是最优的，额外保存一份 _best.pth
                    if avg_val_loss == best_loss:
                        best_ckpt_path = ckpt_path.replace('.pth', '_best.pth')
                        torch.save(save_dict, best_ckpt_path)
                        logger.info(f"🏆 保存最佳模型到：{best_ckpt_path}")
                    save_info = f"💾 已保存 checkpoint: {ckpt_path} (epoch {epoch+1})"
                    logger.info(save_info)
                    txt_logger.write(save_info)
                except Exception as e:
                    logger.error(f"⚠️ 保存checkpoint失败：{e}")
                    txt_logger.write(f"[ERROR] 保存checkpoint失败：{e}")

        # 训练结束，打印总结
        total_train_time = time.time() - total_train_start_time
        final_summary = [
            "="*60,
            f"🎉 训练全部完成！总耗时: {total_train_time/3600:.2f} 小时 ({total_train_time:.0f} 秒)",
            f"🏆 最佳平均损失: {best_loss:.4f}",
            f"📦 最终模型保存路径: {ckpt_path}",
            f"📊 完成训练轮数: {epoch+1 - start_epoch} (计划: {TrainConfig.EPOCHS})",
            "="*60
        ]
        for summary in final_summary:
            logger.info(summary)
            txt_logger.write(summary)

    except KeyboardInterrupt:
        # Ctrl+C 中断处理：保存当前训练状态，下次可以从断点继续
        logger.info("\n⚠️ 检测到用户中断，正在保存当前训练状态...")
        txt_logger.write("\n⚠️ 检测到用户中断，正在保存当前训练状态...")
        try:
            save_dict = {
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optim_state': optimizer.state_dict(),
                'best_loss': best_loss,
                'early_stop_counter': early_stop_counter,
                'interrupted': True  # 标记为中断保存
            }
            if scaler is not None:
                save_dict['scaler_state'] = scaler.state_dict()
            # 保存到 _interrupted.pth，不会覆盖正常的 checkpoint
            interrupt_ckpt_path = ckpt_path.replace('.pth', '_interrupted.pth')
            torch.save(save_dict, interrupt_ckpt_path)
            logger.info(f"💾 已保存中断状态到：{interrupt_ckpt_path}")
            txt_logger.write(f"💾 已保存中断状态到：{interrupt_ckpt_path}")
            logger.info("💡 下次运行时会自动加载 _interrupted.pth 继续训练（需要把文件名改回 joint_model.pth）")
            txt_logger.write("💡 下次运行时会自动加载 _interrupted.pth 继续训练（需要把文件名改回 joint_model.pth）")
        except Exception as e:
            logger.error(f"⚠️ 保存中断状态失败：{e}")
            txt_logger.write(f"[ERROR] 保存中断状态失败：{e}")

    except Exception as e:
        error_log = f"❌ 训练过程中发生致命错误：{str(e)}"
        logger.error(error_log, exc_info=True)
        txt_logger.write(f"[FATAL ERROR] {error_log}")
    finally:
        txt_logger.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# 程序入口
# =============================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    temp_logger = logging.getLogger("OldPhotoRestoration")
    if not os.path.exists(TrainConfig.TRAIN_DATA_DIR):
        os.makedirs(TrainConfig.TRAIN_DATA_DIR, exist_ok=True)
        temp_logger.error(f"❌ 训练数据目录不存在，已创建空目录：{TrainConfig.TRAIN_DATA_DIR}")
        temp_logger.error(f"❌ 请将预处理后的照片放入: {TrainConfig.TRAIN_DATA_DIR}")
        sys.exit(1)
    else:
        img_files = [f for f in os.listdir(TrainConfig.TRAIN_DATA_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tif'))]
        if len(img_files) == 0:
            temp_logger.error(f"❌ 训练数据目录为空：{TrainConfig.TRAIN_DATA_DIR}")
            temp_logger.error(f"❌ 请将预处理后的照片放入该目录后重新运行")
            sys.exit(1)
        try:
            run_train()
        except Exception as e:
            temp_logger.error(f"❌ 训练启动失败：{e}", exc_info=True)
            sys.exit(1)
