import os
import json
import random
import yaml
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from collections import defaultdict
import torchvision.transforms as transforms

# 检查CUDA可用性
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")


# -------------------------- 数据增强定义 --------------------------
def get_augmentation_transforms():
    """定义标准数据增强组合（无破坏性操作，仅增强）"""
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
        transforms.RandomRotation(degrees=15),  # 随机旋转（±15度）
        transforms.RandomResizedCrop(
            size=(256, 256),  # FaceForensics++预处理后尺寸为256x256
            scale=(0.9, 1.0),  # 轻微裁剪（90%-100%区域）
            ratio=(0.9, 1.1)  # 轻微宽高比调整
        ),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05  # 轻微色调调整（避免过度失真）
        )
    ])


def apply_augmentation_gpu(img, aug_transform):
    """基于GPU的高效数据增强"""
    # 转为张量并移至GPU（[H, W, C] -> [1, C, H, W]，归一化到[0,1]）
    img_tensor = transforms.ToTensor()(img).unsqueeze(0).to(device)
    # 应用增强
    augmented_tensor = aug_transform(img_tensor)
    # 转回PIL图像（GPU -> CPU -> numpy -> PIL）
    augmented_np = (augmented_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(augmented_np), "augmented"


def collect_frames(real_dir, fake_datasets):
    """收集FaceForensics++的真实帧和伪造帧（按视频序列+帧号组织）"""
    # 收集真实帧：{ (video_id, frame_id): 真实帧路径 }
    real_frames = {}
    for video_dir in real_dir.iterdir():
        if not video_dir.is_dir():
            continue
        video_id = video_dir.name
        for frame_path in video_dir.glob("*.png"):
            frame_id = frame_path.stem
            real_frames[(video_id, frame_id)] = frame_path

    # 收集每个伪造子数据集的伪造帧：{ dataset_name: { (video_id, frame_id): 伪造帧路径 } }
    fake_frames_dict = {}
    for fake_dataset in fake_datasets:
        dataset_name = fake_dataset["name"]
        fake_dir = Path(fake_dataset["path"])
        fake_frames = {}
        for video_dir in fake_dir.iterdir():
            if not video_dir.is_dir():
                continue
            # 解析伪造视频目录名（如999_960 → 源视频ID=999，目标视频ID=960）
            subdir_name = video_dir.name
            if "_" in subdir_name:
                # 伪造帧对应的真实视频是目标视频（即第二个ID）
                target_video_id = subdir_name.split("_")[-1]
                for frame_path in video_dir.glob("*.png"):
                    frame_id = frame_path.stem
                    # 伪造帧与真实帧的配对规则：同一目标视频ID+同一帧号
                    fake_frames[(target_video_id, frame_id)] = frame_path
        fake_frames_dict[dataset_name] = fake_frames

    return real_frames, fake_frames_dict


def generate_pairs(real_frames, fake_frames_dict, split_ratio, random_seed, sample_ratio, aug_transform, aug_dir):
    """为FaceForensics++生成样本对（真实对+伪造对）"""
    random.seed(random_seed)

    # -------------------------- 核心修改：按视频ID划分，杜绝数据泄露 --------------------------
    # 1. 收集所有唯一的视频ID
    all_video_ids = list(set([video_id for video_id, frame_id in real_frames.keys()]))
    print(f"总视频ID数：{len(all_video_ids)}")

    # 2. 打乱视频ID（确保随机性）
    random.shuffle(all_video_ids)

    # 3. 按视频ID划分训练/验证/测试集（同一视频的所有帧归属于同一数据集）
    train_size = int(len(all_video_ids) * split_ratio[0])
    val_size = int(len(all_video_ids) * split_ratio[1])

    train_video_ids = set(all_video_ids[:train_size])
    val_video_ids = set(all_video_ids[train_size:train_size + val_size])
    test_video_ids = set(all_video_ids[train_size + val_size:])

    print(f"视频ID划分结果：训练{len(train_video_ids)} | 验证{len(val_video_ids)} | 测试{len(test_video_ids)}")

    # 4. 根据视频ID分组帧（确保同一视频的所有帧在同一数据集）
    train_keys = [(v_id, f_id) for v_id, f_id in real_frames.keys() if v_id in train_video_ids]
    val_keys = [(v_id, f_id) for v_id, f_id in real_frames.keys() if v_id in val_video_ids]
    test_keys = [(v_id, f_id) for v_id, f_id in real_frames.keys() if v_id in test_video_ids]

    print(f"帧划分结果：训练{len(train_keys)} | 验证{len(val_keys)} | 测试{len(test_keys)}")

    # 为每个伪造子数据集生成样本对
    all_pairs = {}
    for dataset_name, fake_frames in fake_frames_dict.items():
        dataset_pairs = {
            "0": {"train": {}, "val": {}, "test": {}},  # label=0（真实对）
            "1": {"train": {}, "val": {}, "test": {}}  # label=1（伪造对）
        }

        # 遍历训练/验证/测试集
        for split_name, split_keys in zip(["train", "val", "test"], [train_keys, val_keys, test_keys]):
            # 生成真实对（label=0）
            for key in split_keys:
                video_id, frame_id = key
                real_path = real_frames[key]

                # 1. 原图-原图自配对（占50%）
                if random.random() < 0.5:
                    pair_id = f"real_{video_id}_{frame_id}_original"
                    dataset_pairs["0"][split_name][pair_id] = {
                        "pair_id": pair_id,
                        "image1": str(real_path),
                        "image2": str(real_path),
                        "label": 0,
                        "video_id": video_id,
                        "frame_id": frame_id,
                        "pair_type": "original-original",
                        "augmentation_type": None
                    }

                # 2. 原图-增强图配对（占50%）
                else:
                    try:
                        real_img = Image.open(real_path).convert("RGB")
                        aug_img, aug_type = apply_augmentation_gpu(real_img, aug_transform)
                        aug_path = aug_dir / f"{video_id}_{frame_id}_aug.png"
                        aug_img.save(aug_path)
                    except Exception as e:
                        print(f"生成增强图像失败 {real_path}：{e}")
                        continue

                    pair_id = f"real_{video_id}_{frame_id}_augmented"
                    dataset_pairs["0"][split_name][pair_id] = {
                        "pair_id": pair_id,
                        "image1": str(real_path),
                        "image2": str(aug_path),
                        "label": 0,
                        "video_id": video_id,
                        "frame_id": frame_id,
                        "pair_type": "original-augmented",
                        "augmentation_type": aug_type
                    }

            # 生成伪造对（label=1）
            for key in split_keys:
                video_id, frame_id = key
                real_path = real_frames[key]
                # 检查是否有对应的伪造帧（同一视频ID+同一帧号）
                if key in fake_frames:
                    fake_path = fake_frames[key]
                    pair_id = f"fake_{dataset_name}_{video_id}_{frame_id}"
                    dataset_pairs["1"][split_name][pair_id] = {
                        "pair_id": pair_id,
                        "image1": str(real_path),  # 真实帧
                        "image2": str(fake_path),  # 对应的伪造帧
                        "label": 1,
                        "video_id": video_id,
                        "frame_id": frame_id,
                        "pair_type": "real-fake",
                        "fake_dataset": dataset_name,  # 标记伪造数据集类型
                        "augmentation_type": None
                    }

        all_pairs[dataset_name] = dataset_pairs

    return all_pairs


def generate_contrast_json(config_path):
    """生成FaceForensics++各子数据集的对比学习JSON文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 解析配置
    contrast_config = config['contrast']
    real_dir = Path(contrast_config['real_image_dir'])
    fake_datasets = contrast_config['fake_datasets']
    output_dir = Path(contrast_config['output_file_path'])
    split_ratio = contrast_config.get('split_ratio', [0.7, 0.15, 0.15])
    random_seed = contrast_config.get('random_seed', 42)
    sample_ratio = contrast_config.get('sample_ratio', 1.0)

    print(f"\n=====================================")
    print(f"开始生成FaceForensics++对比学习JSON文件")
    print(f"真实图像目录：{real_dir}")
    print(f"伪造子数据集：{[ds['name'] for ds in fake_datasets]}")
    print(f"随机种子：{random_seed}")
    print(f"抽样比例：{sample_ratio}")
    print(f"=====================================")

    # 初始化增强器
    aug_transform = get_augmentation_transforms()
    aug_dir = real_dir / "augment_real"
    aug_dir.mkdir(exist_ok=True)

    # -------------------------- 1. 收集所有帧信息 --------------------------
    real_frames, fake_frames_dict = collect_frames(real_dir, fake_datasets)
    print(f"\n帧收集结果：")
    print(f"- 真实帧总数：{len(real_frames)}")
    for dataset_name, fake_frames in fake_frames_dict.items():
        print(f"- {dataset_name}伪造帧总数：{len(fake_frames)}")

    # -------------------------- 2. 生成样本对 --------------------------
    all_pairs = generate_pairs(real_frames, fake_frames_dict, split_ratio, random_seed, sample_ratio, aug_transform,
                               aug_dir)

    # -------------------------- 3. 保存JSON文件 --------------------------
    output_dir.mkdir(parents=True, exist_ok=True)
    for dataset_name, dataset_pairs in all_pairs.items():
        # 构建JSON结构
        dataset = {
            f"FaceForensics++_{dataset_name}": dataset_pairs
        }

        # 保存路径
        save_path = output_dir / f"FaceForensics++_{dataset_name}.json"
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)

        # 输出统计信息
        print(f"\n{save_path.name} 统计：")
        print(
            f"- label=0（真实对）：训练{len(dataset_pairs['0']['train'])} | 验证{len(dataset_pairs['0']['val'])} | 测试{len(dataset_pairs['0']['test'])}")
        print(
            f"- label=1（伪造对）：训练{len(dataset_pairs['1']['train'])} | 验证{len(dataset_pairs['1']['val'])} | 测试{len(dataset_pairs['1']['test'])}")
        print(f"- 训练集总样本：{len(dataset_pairs['0']['train']) + len(dataset_pairs['1']['train'])}")
        print(f"- 验证集总样本：{len(dataset_pairs['0']['val']) + len(dataset_pairs['1']['val'])}")
        print(f"- 测试集总样本：{len(dataset_pairs['0']['test']) + len(dataset_pairs['1']['test'])}")
        print(f"✅ {save_path.name} 生成完成！")

    print(f"\n🎉 所有FaceForensics++子数据集JSON文件生成完成！")


if __name__ == "__main__":
    config_path = "./configFF.yaml"
    generate_contrast_json(config_path)