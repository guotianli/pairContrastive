import os
import argparse
from os.path import join
import cv2
import random
import datetime
import time
import yaml
from tqdm import tqdm
import numpy as np
from datetime import timedelta
from copy import deepcopy
from PIL import Image as pil_image

import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.utils.data
import torch.optim as optim
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist

from optimizor.SAM import SAM
from optimizor.LinearLR import LinearDecayLR

from trainer.trainer import Trainer
from detectors import DETECTOR
from dataset import *
from dataset.pair_dataset import PairDataset  # 导入成对数据集
from metrics.utils import parse_metric_for_print
from logger import create_logger, RankFilter

# 解析命令行参数
parser = argparse.ArgumentParser(description='Process some paths.')
parser.add_argument('--detector_path', type=str,
                    default='./config/detector/Mcontrastall.yaml',
                    help='path to detector YAML file')
parser.add_argument("--train_dataset", nargs="+",
                    help="List of training datasets (override config file)")
parser.add_argument("--test_dataset", nargs="+",
                    help="List of testing datasets (override config file)")
parser.add_argument('--no-save_ckpt', dest='save_ckpt', action='store_false', default=True)
parser.add_argument('--no-save_feat', dest='save_feat', action='store_false', default=True)
parser.add_argument("--ddp", action='store_true', default=False)
parser.add_argument('--local_rank', type=int, default=0)
parser.add_argument('--task_target', type=str, default="", help='specify the target of current training task')
args = parser.parse_args()
torch.cuda.set_device(args.local_rank)


def init_seed(config):
    """初始化随机种子，保证实验可复现"""
    if config['manualSeed'] is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    if config['cuda']:
        torch.manual_seed(config['manualSeed'])
        torch.cuda.manual_seed_all(config['manualSeed'])


def prepare_training_data(config):
    """准备训练数据集加载器（基于配置文件all_dataset过滤）"""
    # 核心：从配置文件读取有效数据集列表
    if 'all_dataset' not in config or not isinstance(config['all_dataset'], list) or len(config['all_dataset']) == 0:
        raise ValueError("配置文件中all_dataset必须是非空列表格式！")
    valid_datasets = config['all_dataset']

    # 过滤训练数据集（基于all_dataset）
    if 'train_dataset' not in config or not config['train_dataset']:
        raise ValueError("配置文件中未配置train_dataset字段！")
    config['train_dataset'] = [ds for ds in config['train_dataset'] if ds in valid_datasets]

    # 检查过滤后是否有有效数据集
    if not config['train_dataset']:
        raise ValueError(
            f"无有效训练数据集！\n配置文件train_dataset：{config['train_dataset']}\n仅支持all_dataset中的：{valid_datasets}")

    # 仅加载pair类型数据集（配置强制要求）
    if config.get('dataset_type') != 'pair':
        raise ValueError("配置文件中dataset_type必须设置为pair！")
    train_set = PairDataset(config, mode='train')  # 加载train分支

    # 根据分布式配置创建数据加载器
    if config['ddp']:
        sampler = DistributedSampler(train_set)
        train_data_loader = torch.utils.data.DataLoader(
            dataset=train_set,
            batch_size=config['train_batchSize'],
            num_workers=int(config['workers']),
            collate_fn=train_set.collate_fn,
            sampler=sampler
        )
    else:
        train_data_loader = torch.utils.data.DataLoader(
            dataset=train_set,
            batch_size=config['train_batchSize'],
            shuffle=True,
            num_workers=int(config['workers']),
            collate_fn=train_set.collate_fn,
        )
    return train_data_loader


def prepare_testing_data(config):
    """准备测试/验证数据集加载器（基于配置文件all_dataset过滤，加载val分支）"""
    # 核心：从配置文件读取有效数据集列表
    if 'all_dataset' not in config or not isinstance(config['all_dataset'], list) or len(config['all_dataset']) == 0:
        raise ValueError("配置文件中all_dataset必须是非空列表格式！")
    valid_datasets = config['all_dataset']

    def get_test_data_loader(config, test_name):
        """为单个数据集创建加载器"""
        config = config.copy()
        config['test_dataset'] = test_name

        # 仅支持pair类型数据集
        if config.get('dataset_type') != 'pair':
            raise ValueError("配置文件中dataset_type必须设置为pair！")
        test_set = PairDataset(config, mode='val')  # 加载val分支

        # 使用val_batchSize（优先）或兜底test_batchSize
        val_batch_size = config.get('val_batchSize', config.get('test_batchSize', 16))
        test_data_loader = torch.utils.data.DataLoader(
            dataset=test_set,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=int(config['workers']),
            collate_fn=test_set.collate_fn,
            drop_last=False,
        )
        return test_data_loader

    # 过滤测试数据集（基于all_dataset）
    test_data_loaders = {}
    if 'test_dataset' not in config or not config['test_dataset']:
        raise ValueError("配置文件中未配置test_dataset字段！")
    valid_test_datasets = [ds for ds in config['test_dataset'] if ds in valid_datasets]

    if not valid_test_datasets:
        raise ValueError(
            f"无有效测试数据集！\n配置文件test_dataset：{config['test_dataset']}\n仅支持all_dataset中的：{valid_datasets}")

    for one_test_name in valid_test_datasets:
        test_data_loaders[one_test_name] = get_test_data_loader(config, one_test_name)
    return test_data_loaders


def choose_optimizer(model, config):
    """选择优化器"""
    opt_name = config['optimizer']['type']
    if opt_name == 'sgd':
        optimizer = optim.SGD(
            params=model.parameters(),
            lr=config['optimizer'][opt_name]['lr'],
            momentum=config['optimizer'][opt_name]['momentum'],
            weight_decay=config['optimizer'][opt_name]['weight_decay']
        )
        return optimizer
    elif opt_name == 'adam':
        optimizer = optim.Adam(
            params=model.parameters(),
            lr=config['optimizer'][opt_name]['lr'],
            weight_decay=config['optimizer'][opt_name]['weight_decay'],
            betas=(config['optimizer'][opt_name]['beta1'], config['optimizer'][opt_name]['beta2']),
            eps=config['optimizer'][opt_name]['eps'],
            amsgrad=config['optimizer'][opt_name]['amsgrad'],
        )
        return optimizer
    elif opt_name == 'sam':
        optimizer = SAM(
            model.parameters(),
            optim.SGD,
            lr=config['optimizer'][opt_name]['lr'],
            momentum=config['optimizer'][opt_name]['momentum'],
        )
        return optimizer
    else:
        raise NotImplementedError(f'Optimizer {opt_name} is not implemented')


def choose_scheduler(config, optimizer):
    """选择学习率调度器"""
    if config['lr_scheduler'] is None or config['lr_scheduler'] == 'null':
        return None
    elif config['lr_scheduler'] == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config['lr_step'],
            gamma=config['lr_gamma'],
        )
        return scheduler
    elif config['lr_scheduler'] == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config['lr_T_max'],
            eta_min=config['lr_eta_min'],
        )
        return scheduler
    elif config['lr_scheduler'] == 'linear':
        scheduler = LinearDecayLR(
            optimizer,
            config['nEpochs'],
            int(config['nEpochs'] / 4),
        )
        return scheduler
    else:
        raise NotImplementedError(f'Scheduler {config["lr_scheduler"]} is not implemented')


def choose_metric(config):
    """选择评估指标"""
    metric_scoring = config['metric_scoring']
    if metric_scoring not in ['eer', 'auc', 'acc', 'ap']:
        raise NotImplementedError(f'metric {metric_scoring} is not implemented')
    return metric_scoring


def main():
    """主训练流程"""
    # 加载配置文件
    with open(args.detector_path, 'r') as f:
        config = yaml.safe_load(f)
    with open('/data/Btask/DeepfakeBench_new/training/config/train_config.yaml', 'r') as f:
        config2 = yaml.safe_load(f)
    if 'label_dict' in config:
        config2['label_dict'] = config['label_dict']
    config.update(config2)
    config['local_rank'] = args.local_rank

    # Dry run模式配置
    if config.get('dry_run', False):
        config['nEpochs'] = 0
        config['save_feat'] = False

    # 命令行参数覆盖逻辑（仅当传入时覆盖配置文件）
    if args.train_dataset:
        config['train_dataset'] = args.train_dataset
    if args.test_dataset:
        config['test_dataset'] = args.test_dataset
    config['save_ckpt'] = args.save_ckpt
    config['save_feat'] = args.save_feat
    if config.get('lmdb', False):
        config['dataset_json_folder'] = '../preprocessing/dataset_json'

    # 强制校验核心配置
    required_keys = ['dataset_type', 'train_dataset', 'val_dataset', 'test_dataset', 'all_dataset']
    for key in required_keys:
        if key not in config:
            raise ValueError(f"配置文件中缺少必需字段：{key}")
    if config['dataset_type'] != 'pair':
        raise ValueError("配置文件中dataset_type必须设置为pair！")

    # 动态读取目标数据集名称（基于all_dataset过滤）
    valid_datasets = config['all_dataset']
    if 'test_dataset' in config and config['test_dataset'] and len(config['test_dataset']) > 0:
        valid_test_ds = [ds for ds in config['test_dataset'] if ds in valid_datasets]
        target_dataset_name = valid_test_ds[0] if valid_test_ds else 'avg'
    elif 'train_dataset' in config and config['train_dataset'] and len(config['train_dataset']) > 0:
        valid_train_ds = [ds for ds in config['train_dataset'] if ds in valid_datasets]
        target_dataset_name = valid_train_ds[0] if valid_train_ds else 'avg'
    else:
        target_dataset_name = 'avg'

    # 打印配置读取结果
    logger_path_temp = os.path.join(config['log_dir'], 'temp_verify.log')
    os.makedirs(config['log_dir'], exist_ok=True)
    print(f"=== 配置文件all_dataset：{valid_datasets} ===")
    print(f"=== 训练数据集列表：{config['train_dataset']} ===")
    print(f"=== 目标数据集：{target_dataset_name} ===")
    print(f"=== 注意：训练阶段验证使用的是val分支（test分支仅在单独测试脚本使用）===")

    # 创建日志
    timenow = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    task_str = f"_{config['task_target']}" if config.get('task_target') and config['task_target'] else ""
    logger_path = os.path.join(
        config['log_dir'],
        config['model_name'] + task_str + '_' + timenow
    )
    os.makedirs(logger_path, exist_ok=True)
    logger = create_logger(os.path.join(logger_path, 'training.log'))
    logger.info('Save log to {}'.format(logger_path))
    logger.info(f"=== 配置文件all_dataset：{valid_datasets} ===")
    logger.info(f"=== 训练数据集：{config['train_dataset']} ===")
    logger.info(f"=== 验证数据集：{config['val_dataset']} ===")
    logger.info(f"=== 目标数据集：{target_dataset_name} ===")
    config['ddp'] = args.ddp

    # 打印配置信息
    logger.info("--------------- Configuration ---------------")
    for key, value in config.items():
        logger.info(f"{key}: {value}")

    # 初始化种子
    init_seed(config)

    # 设置cudnn
    if config.get('cudnn', True):
        cudnn.benchmark = True
    if config['ddp']:
        dist.init_process_group(
            backend='nccl',
            timeout=timedelta(minutes=30)
        )
        logger.addFilter(RankFilter(0))

    # 准备数据加载器（核心：基于配置文件all_dataset过滤）
    try:
        train_data_loader = prepare_training_data(config)
        test_data_loaders = prepare_testing_data(config)
        logger.info(f"✅ 训练数据加载器初始化成功，数据集长度：{len(train_data_loader.dataset)}")
        logger.info(f"✅ 验证数据加载器初始化成功，数据集数量：{len(test_data_loaders)}")
    except Exception as e:
        logger.error(f"❌ 数据加载器初始化失败：{str(e)}")
        raise e

    # 初始化模型、优化器、调度器、指标
    if config['model_name'] not in DETECTOR:
        raise KeyError(f"模型 {config['model_name']} 未在注册器中注册")
    model_class = DETECTOR[config['model_name']]
    model = model_class(config).to(torch.device('cuda'))
    optimizer = choose_optimizer(model, config)
    scheduler = choose_scheduler(config, optimizer)
    metric_scoring = choose_metric(config)

    # 初始化训练器
    trainer = Trainer(config, model, optimizer, scheduler, logger, metric_scoring, time_now=timenow)

    # 开始训练
    best_metric = None
    for epoch in range(config.get('start_epoch', 0), config.get('nEpochs', 20) + 1):
        if trainer.early_stop_triggered:
            logger.info(f"早停已触发，提前终止训练（当前epoch：{epoch}）")
            break

        trainer.model.epoch = epoch
        current_best_metric = trainer.train_epoch(
            epoch=epoch,
            train_data_loader=train_data_loader,
            test_data_loaders=test_data_loaders,
        )
        if current_best_metric is not None:
            best_metric = current_best_metric
            logger.info(
                f"===> Epoch[{epoch}] 验证{metric_scoring}：{parse_metric_for_print(best_metric, target_dataset_name)}!")

    # 训练终止日志
    if best_metric is not None:
        logger.info(
            f"训练结束，最佳验证{metric_scoring}（数据集：{target_dataset_name}）：{parse_metric_for_print(best_metric, target_dataset_name)}")
    else:
        logger.info("训练结束：未获得有效最佳指标")

    # 后续逻辑
    if 'svdd' in config['model_name'] and best_metric is not None:
        model.update_R(epoch)
    if scheduler is not None and not trainer.early_stop_triggered:
        scheduler.step()

    # 关闭TensorBoard writers
    for writer in getattr(trainer, 'writers', {}).values():
        writer.close()


if __name__ == '__main__':
    main()