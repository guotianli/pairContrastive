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
            size=(1024, 1024),  # 保持原尺寸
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


def generate_pairs_for_ids(id_set, real_images, fake_info, aug_transform, aug_dir, sample_ratio):
    """为指定身份集合生成样本对（真实对+伪造对）"""
    category_pairs = defaultdict(list)  # 0: 真实对，1: 伪造对

    # -------------------------- 生成同身份真实对（label=0） --------------------------
    for identity in id_set:
        if identity not in real_images:
            continue  # 该身份无真实图，跳过
        real_path = real_images[identity]

        try:
            real_img = Image.open(real_path).convert("RGB")
        except Exception as e:
            print(f"读取真实图像失败 {real_path}：{e}")
            continue

        # 1. 原图-原图自配对（占50%）
        if random.random() < 0.5:
            pair_id = f"real_{identity}_original"
            category_pairs[0].append({
                "pair_id": pair_id,
                "image1": str(real_path),
                "image2": str(real_path),
                "label": 0,
                "identity": identity,
                "pair_type": "original-original",
                "augmentation_type": None
            })

        # 2. 原图-增强图配对（占50%）
        else:
            try:
                aug_img, aug_type = apply_augmentation_gpu(real_img, aug_transform)
                aug_path = aug_dir / f"{identity}_aug.png"
                if not aug_path.exists():
                    aug_img.save(aug_path)
            except Exception as e:
                print(f"生成增强图像失败 {identity}：{e}")
                continue

            pair_id = f"real_{identity}_augmented"
            category_pairs[0].append({
                "pair_id": pair_id,
                "image1": str(real_path),
                "image2": str(aug_path),
                "label": 0,
                "identity": identity,
                "pair_type": "original-augmented",
                "augmentation_type": aug_type
            })

    # -------------------------- 生成目标身份伪造对（label=1） --------------------------
    for source_id in id_set:
        if source_id not in fake_info:
            continue  # 该身份无伪造图，跳过

        for target_id, fake_path in fake_info[source_id]:
            if target_id not in real_images:
                continue  # 目标身份B无真实图，跳过

            target_real_path = real_images[target_id]  # 目标身份B的真实图
            pair_id = f"fake_{source_id}_{target_id}"

            category_pairs[1].append({
                "pair_id": pair_id,
                "image1": str(target_real_path),  # 目标身份B的真实图
                "image2": str(fake_path),  # A→B的伪造图（A_B）
                "label": 1,
                "source_identity": source_id,
                "target_identity": target_id,
                "pair_type": "target_real-fake",
                "augmentation_type": None
            })

    # 按比例抽样（控制样本数量）
    for label in category_pairs:
        if len(category_pairs[label]) == 0:
            continue
        num_samples = max(1, int(len(category_pairs[label]) * sample_ratio))
        category_pairs[label] = random.sample(category_pairs[label], num_samples)

    return category_pairs


def generate_contrast_json(config_path,
                           dataset_name="MegaFaceFTM",
                           output_filename="MegaFaceFTM.json",
                           custom_seed=None,
                           custom_sample_ratio=None):
    """
    生成对比学习JSON文件（身份级划分+按label分组结构）
    :param config_path: 配置文件路径
    :param dataset_name: 数据集名称（JSON内的顶级键）
    :param output_filename: 输出JSON文件名
    :param custom_seed: 自定义随机种子（覆盖配置文件）
    :param custom_sample_ratio: 自定义样本抽样比例（覆盖配置文件）
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 解析配置
    real_dir = Path(config['contrast']['real_image_dir'])  # 真实图像目录
    fake_dir = Path(config['contrast']['fake_image_dir'])  # 伪造图像目录
    output_dir = Path(config['contrast']['output_file_path'])
    save_path = output_dir / output_filename
    split_ratio = config['contrast'].get('split_ratio', [0.7, 0.15, 0.15])
    random_seed = custom_seed if custom_seed is not None else config['contrast'].get('random_seed', 42)
    sample_ratio = custom_sample_ratio if custom_sample_ratio is not None else config['contrast'].get('sample_ratio',
                                                                                                      1.0)

    random.seed(random_seed)
    print(f"\n=====================================")
    print(f"开始生成：{output_filename}")
    print(f"数据集名称：{dataset_name}")
    print(f"随机种子：{random_seed}")
    print(f"抽样比例：{sample_ratio}")
    print(f"=====================================")

    # 初始化增强器
    aug_transform = get_augmentation_transforms()
    aug_dir = real_dir / "augment_real"
    aug_dir.mkdir(exist_ok=True)

    # -------------------------- 1. 收集所有身份和图像信息 --------------------------
    # 真实图像：{身份ID: 路径}
    real_images = {p.stem: p for p in real_dir.glob("*.png") if p.stem.isdigit()}
    real_ids = set(real_images.keys())

    # 伪造图像：{源身份A: [(目标身份B, 伪造图路径)]}
    fake_info = defaultdict(list)
    source_ids = set()
    target_ids = set()

    for fake_path in fake_dir.glob("*.png"):
        fake_name = fake_path.stem
        if "_" in fake_name and fake_name.count("_") == 1:
            source_id, target_id = fake_name.split("_")
            fake_info[source_id].append((target_id, fake_path))
            source_ids.add(source_id)
            target_ids.add(target_id)

    # 所有唯一身份（真实+源+目标）
    all_ids = real_ids.union(source_ids).union(target_ids)
    all_ids = list(all_ids)
    random.shuffle(all_ids)
    print(f"总唯一身份数：{len(all_ids)}（真实{len(real_ids)} + 源{len(source_ids)} + 目标{len(target_ids)}）")

    # -------------------------- 2. 身份级完全划分（训练/验证/测试无重叠） --------------------------
    train_size = int(len(all_ids) * split_ratio[0])
    val_size = int(len(all_ids) * split_ratio[1])

    train_ids = set(all_ids[:train_size])
    val_ids = set(all_ids[train_size:train_size + val_size])
    test_ids = set(all_ids[train_size + val_size:])

    print(f"\n身份划分结果：")
    print(f"- 训练集：{len(train_ids)}个身份（{[id for id in list(train_ids)[:5]]}...）")
    print(f"- 验证集：{len(val_ids)}个身份（{[id for id in list(val_ids)[:5]]}...）")
    print(f"- 测试集：{len(test_ids)}个身份（{[id for id in list(test_ids)[:5]]}...）")

    # -------------------------- 3. 按身份集合生成样本对 --------------------------
    print(f"\n生成样本对（抽样比例：{sample_ratio}）：")

    # 训练集样本对（按label分组）
    train_pairs = generate_pairs_for_ids(train_ids, real_images, fake_info, aug_transform, aug_dir, sample_ratio)
    print(f"- 训练集：真实对{len(train_pairs[0])}，伪造对{len(train_pairs[1])}")

    # 验证集样本对（按label分组）
    val_pairs = generate_pairs_for_ids(val_ids, real_images, fake_info, aug_transform, aug_dir, sample_ratio)
    print(f"- 验证集：真实对{len(val_pairs[0])}，伪造对{len(val_pairs[1])}")

    # 测试集样本对（按label分组）
    test_pairs = generate_pairs_for_ids(test_ids, real_images, fake_info, aug_transform, aug_dir, sample_ratio)
    print(f"- 测试集：真实对{len(test_pairs[0])}，伪造对{len(test_pairs[1])}")

    # -------------------------- 4. 构建JSON结构（按label分组，与第二段代码一致） --------------------------
    dataset = {dataset_name: {
        "0": {"train": {}, "val": {}, "test": {}},  # label=0（真实对）
        "1": {"train": {}, "val": {}, "test": {}}   # label=1（伪造对）
    }}

    # 填充训练集（按label分组）
    for label in [0, 1]:
        if label in train_pairs:
            dataset[dataset_name][str(label)]["train"] = {p["pair_id"]: p for p in train_pairs[label]}
        if label in val_pairs:
            dataset[dataset_name][str(label)]["val"] = {p["pair_id"]: p for p in val_pairs[label]}
        if label in test_pairs:
            dataset[dataset_name][str(label)]["test"] = {p["pair_id"]: p for p in test_pairs[label]}

    # -------------------------- 5. 保存JSON并输出统计 --------------------------
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"\n{output_filename} 统计：")
    print(f"- 保存路径：{save_path}")
    print(f"- label=0（真实对）：训练{len(dataset[dataset_name]['0']['train'])} | 验证{len(dataset[dataset_name]['0']['val'])} | 测试{len(dataset[dataset_name]['0']['test'])}")
    print(f"- label=1（伪造对）：训练{len(dataset[dataset_name]['1']['train'])} | 验证{len(dataset[dataset_name]['1']['val'])} | 测试{len(dataset[dataset_name]['1']['test'])}")
    print(f"- 训练集总样本：{len(dataset[dataset_name]['0']['train']) + len(dataset[dataset_name]['1']['train'])}")
    print(f"- 验证集总样本：{len(dataset[dataset_name]['0']['val']) + len(dataset[dataset_name]['1']['val'])}")
    print(f"- 测试集总样本：{len(dataset[dataset_name]['0']['test']) + len(dataset[dataset_name]['1']['test'])}")
    print(f"✅ {output_filename} 生成完成！\n")


if __name__ == "__main__":
    config_path = "./config.yaml"

    # 生成三个JSON文件（结构与第二段代码一致，身份级划分）
    json_configs = [
        {
            "dataset_name": "MegaFaceLCR",
            "output_filename": "MegaFaceLCR.json",
            "custom_seed": 42,
            "custom_sample_ratio": 1.0
        },
        {
            "dataset_name": "MegaFaceIDI",
            "output_filename": "MegaFaceIDI.json",
            "custom_seed": 43,
            "custom_sample_ratio": 1.0
        },
        {
            "dataset_name": "MegaFaceFTM",
            "output_filename": "MegaFaceFTM.json",
            "custom_seed": 44,
            "custom_sample_ratio": 1.0
        }
    ]

    # 依次生成
    for idx, cfg in enumerate(json_configs, 1):
        print(f"\n========== 生成第{idx}个JSON文件 ==========")
        generate_contrast_json(
            config_path=config_path,
            dataset_name=cfg["dataset_name"],
            output_filename=cfg["output_filename"],
            custom_seed=cfg["custom_seed"],
            custom_sample_ratio=cfg["custom_sample_ratio"]
        )

    print("🎉 三个JSON文件生成完成（身份级划分+按label分组结构）！")