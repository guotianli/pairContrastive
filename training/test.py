import os
import csv
import numpy as np
from os.path import join, basename, splitext
import cv2
import random
import datetime
import time
import yaml
import pickle
from tqdm import tqdm
from copy import deepcopy
from PIL import Image as pil_image
from metrics.utils import get_test_metrics
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import torch.utils.data
import torch.optim as optim

# 导入适配后的数据集
from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from dataset.pair_dataset import PairDataset

from trainer.trainer import Trainer
from detectors import DETECTOR
from metrics.base_metrics_class import Recorder
from collections import defaultdict

import argparse
from logger import create_logger

# 构建命令行参数（保留你的测试命令格式）
parser = argparse.ArgumentParser(description='Process some paths.')
parser.add_argument('--detector_path', type=str,
                    default='/home/zhiyuanyan/DeepfakeBench/training/config/detector/resnet34.yaml',
                    help='path to detector YAML file')
parser.add_argument("--test_dataset", nargs="+", help="List of test datasets (MegaFaceIDI/MegaFaceFTM/MegaFaceLCR)")
parser.add_argument('--weights_path', type=str,
                    default='/mntcephfs/lab_data/zhiyuanyan/benchmark_results/auc_draw/cnn_aug/resnet34_2023-05-20-16-57-22/test/FaceForensics++/ckpt_epoch_9_best.pth',
                    help='path to pre-trained model weights')
parser.add_argument('--dataset_mode', type=str, default='test', choices=['train', 'val', 'test'],
                    help='Dataset mode (train/val/test) - 严格对应 JSON 中的分支')
args = parser.parse_args()

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 生成唯一的测试结果根目录名称（结合检测器名+权重名+时间戳，确保唯一性）
def get_unique_test_dir():
    """生成唯一的test文件夹名称，区分不同运行命令的结果"""
    # 提取检测器配置文件名（不带后缀）
    detector_name = splitext(basename(args.detector_path))[0]
    # 提取权重文件名（不带后缀）
    weights_name = splitext(basename(args.weights_path))[0]
    # 时间戳（精确到秒，防止同一检测器+权重重复运行）
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    # 组合成唯一文件夹名：test_检测器名_权重名_时间戳
    unique_dir = f"test_{detector_name}_{weights_name}_{timestamp}"
    return unique_dir


# 全局唯一测试目录（整个脚本只生成一次）
UNIQUE_TEST_DIR = get_unique_test_dir()


def init_seed(config):
    """初始化随机种子"""
    if config['manualSeed'] is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    torch.manual_seed(config['manualSeed'])
    if config['cuda']:
        torch.cuda.manual_seed_all(config['manualSeed'])


def prepare_testing_data(config, dataset_mode):
    """准备数据加载器（严格按 dataset_mode 加载 JSON 对应分支，强制校验样本有效性）"""

    def get_test_data_loader(config, test_name, mode):
        config = config.copy()
        config['dataset_name'] = test_name  # 传递数据集名称，用于加载对应 JSON
        config['test_dataset'] = test_name

        # 直接使用 PairDataset（已适配成对数据，返回完整字段，移除多余的 AbstractDataset 尝试）
        test_set = PairDataset(
            config=config,
            mode=mode,
        )

        # 强制校验：样本数必须大于0（无兜底，直接报错暴露问题）
        if len(test_set) == 0:
            raise ValueError(
                f"数据集 {test_name} 的 {mode} 分支样本数为0！\n"
                f"请检查：1. JSON文件是否生成成功 2. JSON文件路径是否正确 3. 图像路径是否有效 4. 标签映射是否匹配"
            )

        # 构建数据加载器（禁用 shuffle，保持 val/test 数据有序）
        test_data_loader = torch.utils.data.DataLoader(
            dataset=test_set,
            batch_size=config['test_batchSize'],
            shuffle=False,  # val/test 模式禁止打乱，保证结果可复现
            num_workers=int(config['workers']),
            collate_fn=test_set.collate_fn,
            drop_last=False
        )
        return test_data_loader

    test_data_loaders = {}
    for one_test_name in config['test_dataset']:
        print(f"\n准备 {one_test_name} 的 {dataset_mode} 分支数据...")
        test_data_loaders[one_test_name] = get_test_data_loader(config, one_test_name, dataset_mode)

    return test_data_loaders


def test_one_dataset(model, data_loader, dataset_mode, cam_save_dir, timestamp):
    """测试单个数据集（严格收集所有相似度指标，对应 JSON 分支，无兜底）"""
    # 基础数据列表
    prediction_lists = []  # 预测 prob
    label_lists = []  # 真实标签（0/1）
    image1_path_lists = []  # 图像1路径（JSON 中的 image1）
    image2_path_lists = []  # 图像2路径（JSON 中的 image2）
    pair_id_lists = []  # 样本对 ID（JSON 中的 pair_id）

    # 仅保留检测器实际返回的相似度指标
    sim_lists = []  # 融合后的SIM
    sim_prob_lists = []  # SIM概率（映射到0-1）
    cos_sim_lists = []  # 余弦相似度

    # 强制校验：数据加载器不能为空
    if len(data_loader) == 0:
        raise ValueError("数据加载器为空，无有效批次数据可迭代")

    for i, data_dict in tqdm(enumerate(data_loader), total=len(data_loader), desc=f"测试 {dataset_mode} 分支"):
        # 1. 数据预处理与设备迁移（强制校验数据字典包含必要键）
        required_keys = ['label', 'image1', 'image2', 'image1_path', 'image2_path', 'pair_id']
        for key in required_keys:
            if key not in data_dict:
                raise KeyError(f"数据字典缺少必要键 {key}，无法继续测试")

        label = data_dict['label'].to(device)
        image1_paths = data_dict['image1_path']
        image2_paths = data_dict['image2_path']
        pair_ids = data_dict['pair_id']

        # 成对图像移至 GPU（兼容模型输入，确保形状为 [B, 3, H, W]，转为float匹配模型权重）
        data_dict['image1'] = data_dict['image1'].to(device).float()
        data_dict['image2'] = data_dict['image2'].to(device).float()
        data_dict['label'] = label

        # 强制校验：图像张量形状正确（避免隐性维度错误）
        if len(data_dict['image1'].shape) != 4 or data_dict['image1'].shape[1] != 3:
            raise ValueError(f"image1 张量形状错误，期望 [B, 3, H, W]，实际 {data_dict['image1'].shape}")

        # 2. 模型前向推理（无梯度，inference=True 触发所有相似度计算和 CAM 数据返回）
        with torch.no_grad():
            predictions = model(data_dict, inference=True)

        # 调用模型的 visualize_cam 方法（参数匹配：补充 labels 参数，修复核心错误）
        model.visualize_cam(
            pred_dict=predictions,
            image1_paths=image1_paths,
            image2_paths=image2_paths,
            pair_ids=pair_ids,
            labels=data_dict['label'].cpu().numpy().tolist(),  # 【新增】补全缺失的 labels 参数
            save_dir=cam_save_dir,
            timestamp=timestamp
        )

        # 3. 修正：仅校验检测器实际返回的键
        required_pred_keys = ['prob', 'sim', 'sim_prob']
        for key in required_pred_keys:
            if key not in predictions:
                raise KeyError(f"模型预测结果缺少 {key} 键，无法收集相似度数据")

        # 兼容处理：如果检测器返回cos_sim则使用，否则从sim字段映射
        if 'cos_sim' in predictions:
            cos_sim = predictions['cos_sim']
        else:
            # 从sim字段映射（因为检测器中sim就是cos_sim加扰动）
            cos_sim = predictions['sim']

        # 4. 收集批次数据（转 CPU 避免显存泄漏，强制校验批次长度一致）
        batch_size = label.shape[0]
        if len(image1_paths) != batch_size or len(pair_ids) != batch_size:
            raise ValueError(
                f"批次数据长度不匹配：label批次大小{batch_size}，image1_paths{len(image1_paths)}，pair_ids{len(pair_ids)}"
            )

        # 基础数据转numpy
        label_np = label.cpu().detach().numpy()
        prob_np = predictions['prob'].cpu().detach().numpy()

        # 仅处理检测器实际返回的相似度指标
        sim_np = predictions['sim'].cpu().detach().numpy()
        sim_prob_np = predictions['sim_prob'].cpu().detach().numpy()
        cos_sim_np = cos_sim.cpu().detach().numpy()

        # 5. 填充列表（保证数据与样本对一一对应）
        label_lists.extend(label_np)
        prediction_lists.extend(prob_np)
        sim_lists.extend(sim_np)
        sim_prob_lists.extend(sim_prob_np)
        cos_sim_lists.extend(cos_sim_np)
        image1_path_lists.extend(image1_paths)
        image2_path_lists.extend(image2_paths)
        pair_id_lists.extend(pair_ids)

    # 6. 强制校验：收集的数据非空
    if len(prediction_lists) == 0 or len(label_lists) == 0:
        raise ValueError("测试完成后未收集到有效预测数据或标签数据")

    # 返回核心数据（仅包含检测器实际返回的指标）
    return (
        np.array(prediction_lists),
        np.array(label_lists),
        np.array(sim_lists),
        np.array(sim_prob_lists),
        np.array(cos_sim_lists),
        image1_path_lists,
        image2_path_lists,
        pair_id_lists
    )


def save_test_results(
        dataset_name, dataset_mode, pair_ids, image1_paths, image2_paths,
        true_labels, pred_probs, sims, sim_probs, cos_sims
):
    """保存测试结果（仅保留检测器实际返回的相似度指标）"""
    # 构建保存目录：根目录为全局唯一的test文件夹，内部按dataset_mode分类
    save_dir = join(UNIQUE_TEST_DIR, dataset_mode)
    cam_save_dir = join(save_dir, f"{dataset_name}_cam_visualizations")  # CAM单独子目录
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(cam_save_dir, exist_ok=True)

    # 文件名包含：数据集名称 + mode + 时间戳（避免覆盖）
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    save_path = join(save_dir, f'{dataset_name}_{dataset_mode}_result_{timestamp}.csv')

    # 强制校验：数据长度一致（仅在传入真实数据时校验）
    if len(pair_ids) > 0 and len(image1_paths) > 0:
        data_lengths = [
            len(true_labels), len(pred_probs), len(sims), len(sim_probs),
            len(cos_sims), len(pair_ids), len(image1_paths)
        ]
        if len(set(data_lengths)) != 1:
            raise ValueError(f"保存结果时数据长度不匹配：{data_lengths}")

        # 写入 CSV 文件（UTF-8 编码，支持中文路径）
        with open(save_path, 'w', newline='', encoding='utf-8') as csvfile:
            # 仅保留实际有数据的字段
            fieldnames = [
                'pair_id', 'image1_path', 'image2_path', 'true_label', 'pred_prob',
                'sim', 'sim_prob', 'cos_sim'
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            # 写入表头
            writer.writeheader()
            # 写入每一行数据
            for i in range(len(pred_probs)):
                writer.writerow({
                    'pair_id': pair_ids[i],
                    'image1_path': image1_paths[i],
                    'image2_path': image2_paths[i],
                    'true_label': int(true_labels[i]),
                    'pred_prob': float(pred_probs[i]),
                    'sim': float(sims[i]),  # 融合SIM
                    'sim_prob': float(sim_probs[i]),  # SIM概率
                    'cos_sim': float(cos_sims[i])  # 余弦相似度
                })

    print(f"\n✅ 结果已保存至：{save_path}")
    print(f"✅ CAM可视化结果已保存至：{cam_save_dir}")
    return save_path, cam_save_dir, timestamp


def test_epoch(model, test_data_loaders, dataset_mode):
    """测试所有数据集（仅保存检测器实际返回的相似度指标）"""
    model.eval()
    metrics_all_datasets = {}

    for key in test_data_loaders.keys():
        # 1. 先获取空的保存路径、CAM目录和时间戳（仅用于创建目录）
        save_path, cam_save_dir, timestamp = save_test_results(
            dataset_name=key,
            dataset_mode=dataset_mode,
            pair_ids=[],
            image1_paths=[],
            image2_paths=[],
            true_labels=[],
            pred_probs=[],
            sims=[],
            sim_probs=[],
            cos_sims=[]
        )

        # 2. 测试单个数据集（加载对应 mode 分支，传入CAM相关参数）
        (
            predictions_nps, label_nps, sim_nps, sim_prob_nps,
            cos_sim_nps, image1_paths, image2_paths, pair_ids
        ) = test_one_dataset(
            model, test_data_loaders[key], dataset_mode, cam_save_dir, timestamp
        )

        # 3. 严格校验：数据长度完全一致
        data_lengths = [
            len(predictions_nps), len(label_nps), len(sim_nps), len(sim_prob_nps),
            len(cos_sim_nps), len(image1_paths), len(pair_ids)
        ]
        if len(set(data_lengths)) != 1:
            raise ValueError(f"数据集 {key} 数据长度不匹配：{data_lengths}")

        # 4. 生成 img_names（严格基于 pair_id 和 image1 文件名）
        img_names = [f"{pair_id}_{os.path.basename(img1_path)}" for pair_id, img1_path in zip(pair_ids, image1_paths)]

        # 5. 计算评估指标（基于成对样本标签）
        metric_one_dataset = get_test_metrics(
            y_pred=predictions_nps,
            y_true=label_nps,
            img_names=img_names
        )
        metrics_all_datasets[key] = metric_one_dataset

        # 6. 重新保存完整结果
        save_test_results(
            dataset_name=key,
            dataset_mode=dataset_mode,
            pair_ids=pair_ids,
            image1_paths=image1_paths,
            image2_paths=image2_paths,
            true_labels=label_nps,
            pred_probs=predictions_nps,
            sims=sim_nps,
            sim_probs=sim_prob_nps,
            cos_sims=cos_sim_nps
        )

        # 7. 打印指标信息
        tqdm.write(f"\n=== 数据集：{key} | 分支：{dataset_mode} ===")
        for k, v in metric_one_dataset.items():
            if k not in ['pred', 'label'] and isinstance(v, (int, float, np.number)):
                tqdm.write(f"{k}: {v:.6f}")
        # 打印相似度统计信息
        tqdm.write(f"相似度统计 - 融合SIM：均值={np.mean(sim_nps):.4f}，标准差={np.std(sim_nps):.4f}")
        tqdm.write(f"余弦相似度：均值={np.mean(cos_sim_nps):.4f}，标准差={np.std(cos_sim_nps):.4f}")

    return metrics_all_datasets


@torch.no_grad()
def inference(model, data_dict):
    """推理封装（保持与模型 forward 方法兼容）"""
    return model(data_dict, inference=True)


def main():
    # 打印全局唯一测试目录，方便确认
    print(f"\n📌 本次测试结果将保存至：{UNIQUE_TEST_DIR}")

    # 1. 加载配置文件（强制校验文件存在）
    if not os.path.exists(args.detector_path):
        raise FileNotFoundError(f"检测器配置文件不存在：{args.detector_path}")
    with open(args.detector_path, 'r') as f:
        config = yaml.safe_load(f)

    test_config_path = './config/test_config.yaml'
    if not os.path.exists(test_config_path):
        raise FileNotFoundError(f"测试配置文件不存在：{test_config_path}")
    with open(test_config_path, 'r') as f:
        config2 = yaml.safe_load(f)

    config.update(config2)

    # 2. 覆盖命令行参数
    if args.test_dataset:
        config['test_dataset'] = args.test_dataset
    else:
        raise ValueError("未指定测试数据集，请通过 --test_dataset 参数传入")

    if args.weights_path and not os.path.exists(args.weights_path):
        raise FileNotFoundError(f"预训练权重文件不存在：{args.weights_path}")
    if args.weights_path:
        config['weights_path'] = args.weights_path

    # 关键：启用 CAM 功能（测试阶段需要）
    config['cam']['enable'] = True
    config['cam']['output_size'] = (config.get('resolution', 256), config.get('resolution', 256))

    dataset_mode = args.dataset_mode  # 要加载的 JSON 分支（train/val/test）

    # 3. 初始化配置
    init_seed(config)
    if config['cudnn']:
        cudnn.benchmark = True

    # 4. 准备数据加载器
    print(f"\n=====================================")
    print(f"开始加载 {dataset_mode} 分支数据...")
    print(f"测试数据集：{args.test_dataset}")
    print(f"=====================================")
    test_data_loaders = prepare_testing_data(config, dataset_mode)

    # 5. 加载模型与预训练权重
    if config['model_name'] not in DETECTOR:
        raise KeyError(f"检测器 {config['model_name']} 未在注册器中注册")
    model_class = DETECTOR[config['model_name']]
    model = model_class(config).to(device)
    weights_path = args.weights_path

    if weights_path and os.path.exists(weights_path):
        try:
            ckpt = torch.load(weights_path, map_location=device)
            model.load_state_dict(ckpt, strict=True)
            print(f'\n=== 成功加载预训练权重：{weights_path} ===')
        except Exception as e:
            raise Exception(f'加载预训练权重失败：{e}') from e
    else:
        print('\n=== 未找到有效预训练权重，使用模型随机初始化参数 ===')

    # 6. 开始测试
    print(f"\n=====================================")
    print(f"开始测试 {dataset_mode} 分支...")
    print(f"=====================================")
    best_metric = test_epoch(model, test_data_loaders, dataset_mode)

    # 7. 打印最终结果
    print(f"\n=====================================")
    print(f"✅ 所有数据集 {dataset_mode} 分支测试完成！")
    print(f"✅ 结果根目录：{UNIQUE_TEST_DIR}")
    print(f"✅ CSV文件包含：预测概率、融合SIM、SIM概率、余弦相似度")
    print(f"=====================================")


if __name__ == '__main__':
    main()