"""
基于facenet-pytorch的GPU预处理脚本（适配FaceForensics++多数据集，仅保存PNG图像）
"""

import os
import sys
import time
import cv2
import yaml
import logging
import datetime
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
from facenet_pytorch import MTCNN
from skimage import transform as trans


# 初始化GPU设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
logger = None  # 全局日志器


def create_logger(log_path):
    """创建日志记录器"""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    fh = logging.FileHandler(log_path)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


def extract_aligned_face(mtcnn, image, output_size=256):
    """基于GPU提取并对齐人脸（仅返回裁剪后的图像，不生成81点关键点）"""
    def img_align_crop(img, landmark, outsize):
        """对齐裁剪人脸"""
        target_size = [112, 112]
        dst = np.array([
            [30.2946, 51.6963],
            [65.5318, 51.5014],
            [48.0252, 71.7366],
            [33.5493, 92.3655],
            [62.7299, 92.2041]], dtype=np.float32)

        if target_size[1] == 112:
            dst[:, 0] += 8.0

        dst[:, 0] = dst[:, 0] * outsize[0] / target_size[0]
        dst[:, 1] = dst[:, 1] * outsize[1] / target_size[1]

        tform = trans.SimilarityTransform()
        tform.estimate(landmark.astype(np.float32), dst)
        M = tform.params[0:2, :]

        img = cv2.warpAffine(img, M, (outsize[1], outsize[0]))
        return cv2.resize(img, (outsize[1], outsize[0]))

    # 转换为RGB并转为Tensor（facenet-pytorch要求）
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # MTCNN检测（返回边界框和关键点）
    boxes, probs, landmarks = mtcnn.detect(rgb, landmarks=True)
    if boxes is None:
        return None

    # 选择置信度最高的人脸
    max_idx = np.argmax(probs)
    landmarks_5 = landmarks[max_idx].astype(np.int32)  # 仅用于对齐的5个关键点

    # 对齐裁剪人脸
    cropped_rgb = img_align_crop(rgb, landmarks_5, (output_size, output_size))
    cropped_bgr = cv2.cvtColor(cropped_rgb, cv2.COLOR_RGB2BGR)

    return cropped_bgr  # 仅返回裁剪后的图像，不再生成81点关键点


def process_single_image(image_path, input_dir, output_dir, mtcnn, output_size):
    """处理单张图像（仅保存PNG，不保存NPY）"""
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            logger.warning(f"无法读取图像: {image_path}")
            return False

        cropped_face = extract_aligned_face(
            mtcnn=mtcnn,
            image=image,
            output_size=output_size
        )

        if cropped_face is None:
            logger.warning(f"未检测到人脸: {image_path}")
            return False

        # 保存图像（保持原目录结构）
        relative_path = image_path.relative_to(input_dir)
        save_dir = output_dir / relative_path.parent
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"{image_path.stem}.png"
        cv2.imwrite(str(save_path), cropped_face)

        return True

    except Exception as e:
        logger.error(f"处理图像失败 {image_path}: {str(e)}")
        return False


def process_folder(input_dir, output_dir, output_size):
    """处理单个文件夹（递归处理子文件夹）"""
    if not input_dir.exists():
        logger.error(f"输入目录不存在: {input_dir}")
        return 0, 0

    # 遍历所有图像文件（递归到子文件夹）
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.PNG']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(input_dir.glob(f"**/{ext}"))
    image_paths = [p for p in image_paths if p.is_file()]

    if not image_paths:
        logger.warning(f"文件夹 {input_dir} 中未找到图像")
        return 0, 0

    logger.info(f"开始处理文件夹: {input_dir}，共{len(image_paths)}张图像")

    # 初始化MTCNN（GPU加速）
    mtcnn = MTCNN(
        image_size=output_size,
        margin=0,
        min_face_size=20,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        post_process=True,
        device=device
    )

    start_time = time.time()
    success_count = 0

    for img_path in tqdm(image_paths, desc=f"处理 {input_dir.name}"):
        if process_single_image(
            image_path=img_path,
            input_dir=input_dir,
            output_dir=output_dir,
            mtcnn=mtcnn,
            output_size=output_size
        ):
            success_count += 1

    duration = (time.time() - start_time) / 60
    logger.info(
        f"文件夹 {input_dir} 处理完成："
        f"成功 {success_count}/{len(image_paths)} 张，耗时 {duration:.2f} 分钟"
    )
    return success_count, len(image_paths)


def main():
    global logger
    config_path = 'configFF.yaml'
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"加载配置文件失败: {str(e)}")
        sys.exit(1)

    # 读取FaceForensics++预处理配置
    preprocess_config = config.get('preprocess', {})
    if preprocess_config.get('dataset_name') != "FaceForensics++":
        print("配置文件中dataset_name需设为FaceForensics++")
        sys.exit(1)

    # 真实图像配置
    real_input_dir = Path(preprocess_config.get('real_input_dir'))
    real_output_dir = Path(preprocess_config.get('real_output_dir'))

    # 伪造图像配置（多数据集列表）
    fake_datasets = preprocess_config.get('fake_datasets', [])

    # 通用配置
    output_size = preprocess_config.get('output_size', 256)
    log_dir = Path(preprocess_config.get('log_dir', './logs/preprocess'))

    # 检查必要配置
    if not real_input_dir or not real_output_dir:
        print("缺少真实图像输入/输出目录配置")
        sys.exit(1)
    if not fake_datasets:
        print("缺少伪造图像数据集配置")
        sys.exit(1)

    # 创建输出目录
    real_output_dir.mkdir(parents=True, exist_ok=True)
    for fake_dataset in fake_datasets:
        Path(fake_dataset['fake_output_dir']).mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # 初始化日志
    log_file = log_dir / f"preprocess_FaceForensics++_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logger = create_logger(str(log_file))
    logger.info("===== 开始FaceForensics++预处理 =====")
    logger.info(f"使用设备: {device}")
    logger.info(f"真实图像输入: {real_input_dir} → 输出: {real_output_dir}")
    for fake_dataset in fake_datasets:
        logger.info(f"伪造图像输入: {fake_dataset['fake_input_dir']} → 输出: {fake_dataset['fake_output_dir']}")
    logger.info(f"输出分辨率: {output_size}x{output_size}")

    # 处理真实图像
    real_success, real_count = process_folder(real_input_dir, real_output_dir, output_size)

    # 处理所有伪造图像数据集
    total_fake_success = 0
    total_fake_count = 0
    for fake_dataset in fake_datasets:
        fake_input_dir = Path(fake_dataset['fake_input_dir'])
        fake_output_dir = Path(fake_dataset['fake_output_dir'])
        fake_success, fake_count = process_folder(fake_input_dir, fake_output_dir, output_size)
        total_fake_success += fake_success
        total_fake_count += fake_count

    # 统计结果
    logger.info("\n===== FaceForensics++预处理完成 =====")
    logger.info(f"真实图像处理: 成功 {real_success}/{real_count} 张")
    logger.info(f"伪造图像处理: 成功 {total_fake_success}/{total_fake_count} 张")
    logger.info(f"总处理结果: 成功 {real_success+total_fake_success}/{real_count+total_fake_count} 张")


if __name__ == '__main__':
    main()