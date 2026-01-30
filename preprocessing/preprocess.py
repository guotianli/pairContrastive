"""
基于facenet-pytorch的GPU预处理脚本（适配MegaFaceFTM）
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
from facenet_pytorch import MTCNN  # 改用facenet-pytorch的MTCNN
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
    """基于GPU提取并对齐人脸，生成81个关键点"""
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
        return None, None

    # 选择置信度最高的人脸
    max_idx = np.argmax(probs)
    box = boxes[max_idx]
    landmarks_5 = landmarks[max_idx].astype(np.int32)  # 5个关键点

    # 对齐裁剪人脸
    cropped_rgb = img_align_crop(rgb, landmarks_5, (output_size, output_size))
    cropped_bgr = cv2.cvtColor(cropped_rgb, cv2.COLOR_RGB2BGR)

    # 生成81个关键点（前5个有效，其余补0）
    landmarks_81 = np.zeros((81, 2), dtype=np.int32)
    landmarks_81[:5] = landmarks_5

    return cropped_bgr, landmarks_81


def process_single_image(image_path, input_dir, output_dir, mtcnn, output_size):
    """处理单张图像"""
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            logger.warning(f"无法读取图像: {image_path}")
            return False

        cropped_face, landmarks_81 = extract_aligned_face(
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

        # 保存关键点
        landmark_dir = output_dir / "landmarks" / relative_path.parent
        landmark_dir.mkdir(parents=True, exist_ok=True)
        landmark_path = landmark_dir / f"{image_path.stem}.npy"
        np.save(str(landmark_path), landmarks_81)

        return True

    except Exception as e:
        logger.error(f"处理图像失败 {image_path}: {str(e)}")
        return False


def process_folder(input_dir, output_dir, output_size):
    """处理单个文件夹"""
    if not input_dir.exists():
        logger.error(f"输入目录不存在: {input_dir}")
        return 0, 0

    # 遍历所有图像文件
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
    config_path = 'config.yaml'
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"加载配置文件失败: {str(e)}")
        sys.exit(1)

    # 读取MegaFaceFTM预处理配置
    preprocess_config = config.get('preprocess', {})
    if preprocess_config.get('dataset_name') != "MegaFaceFTM":
        print("配置文件中dataset_name需设为MegaFaceFTM")
        sys.exit(1)

    input_dir1 = Path(preprocess_config.get('input_dir1'))
    input_dir2 = Path(preprocess_config.get('input_dir2'))
    output_dir1 = Path(preprocess_config.get('output_dir1'))
    output_dir2 = Path(preprocess_config.get('output_dir2'))
    output_size = preprocess_config.get('output_size', 256)
    log_dir = Path(preprocess_config.get('log_dir', './logs/preprocess'))

    # 检查必要配置
    required = [('input_dir1', input_dir1), ('input_dir2', input_dir2),
                ('output_dir1', output_dir1), ('output_dir2', output_dir2)]
    for name, path in required:
        if not path:
            print(f"缺少配置 {name}")
            sys.exit(1)

    # 创建输出目录
    output_dir1.mkdir(parents=True, exist_ok=True)
    output_dir2.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # 初始化日志
    log_file = log_dir / f"preprocess_MegaFaceFTM_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logger = create_logger(str(log_file))
    logger.info("===== 开始MegaFaceFTM预处理 =====")
    logger.info(f"使用设备: {device}")
    logger.info(f"真实图像输入: {input_dir1} → 输出: {output_dir1}")
    logger.info(f"伪造图像输入: {input_dir2} → 输出: {output_dir2}")
    logger.info(f"输出分辨率: {output_size}x{output_size}")

    # 处理真实图像和伪造图像
    success1, count1 = process_folder(input_dir1, output_dir1, output_size)
    success2, count2 = process_folder(input_dir2, output_dir2, output_size)

    # 统计结果
    logger.info("\n===== MegaFaceFTM预处理完成 =====")
    logger.info(f"真实图像处理: 成功 {success1}/{count1} 张")
    logger.info(f"伪造图像处理: 成功 {success2}/{count2} 张")
    logger.info(f"总处理结果: 成功 {success1+success2}/{count1+count2} 张")


if __name__ == '__main__':
    main()