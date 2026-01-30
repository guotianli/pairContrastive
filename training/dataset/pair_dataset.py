
import sys
import lmdb

sys.path.append('.')

import os
import math
import yaml
import glob
import json
import numpy as np
from copy import deepcopy
import cv2
import random
from PIL import Image
from collections import defaultdict

import torch
from torch.autograd import Variable
from torch.utils import data
from torchvision import transforms as T

import albumentations as A
from .albu import IsotropicResize
# 导入抽象基类（仅使用其工具方法，不依赖其初始化逻辑）
from .abstract_dataset import DeepfakeAbstractBaseDataset

FFpp_pool = ['FaceForensics++', 'FaceShifter', 'DeepFakeDetection', 'FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT']


class PairDataset(DeepfakeAbstractBaseDataset):
    """
    适配成对JSON数据的数据集类（image1 + image2 成对输入）
    """

    def __init__(self, config=None, mode='train'):
        """
        重写初始化方法，跳过父类对 'frames' 键的依赖，直接初始化必要参数
        """
        # 不调用 super().__init__(config, mode)，避免执行父类的传统单图JSON加载逻辑
        self.config = config
        self.mode = mode
        self.lmdb = config.get('lmdb', False)
        self.transform = self.init_data_aug_method()  # 复用父类的数据增强初始化方法

        # ========== 新增：初始化 numpy 随机种子，避免多进程冲突 ==========
        np.random.seed(self.config.get('manualSeed', 1024))
        random.seed(self.config.get('manualSeed', 1024))

        # ========== 核心修改1：从配置文件读取 all_dataset 作为合法数据集列表（不再硬编码） ==========
        # 从配置文件中提取 all_dataset，作为合法数据集列表
        self.valid_datasets = self.config.get('all_dataset', [])
        # 校验：配置文件中的 all_dataset 必须是非空列表格式
        if not isinstance(self.valid_datasets, list) or len(self.valid_datasets) == 0:
            raise ValueError("配置文件中的 all_dataset 必须是非空列表格式，请检查yaml配置")

        # 训练模式：提取 train_dataset 列表第一个元素（确保为字符串）
        if self.mode == 'train':
            if not isinstance(self.config.get('train_dataset'), list) or len(self.config['train_dataset']) == 0:
                raise ValueError("train_dataset 必须是非空列表格式")
            self.dataset_name = self.config['train_dataset'][0]
        elif self.mode == 'val':  # 新增 val 分支单独处理
            if not isinstance(self.config.get('val_dataset'), list) or len(self.config['val_dataset']) == 0:
                raise ValueError("val_dataset 必须是非空列表格式")
            self.dataset_name = self.config['val_dataset'][0]
        else:  # test 模式
            test_dataset = self.config.get('test_dataset', [])
            if isinstance(test_dataset, list):
                if len(test_dataset) == 0:
                    raise ValueError("test_dataset 必须是非空列表或字符串格式")
                self.dataset_name = test_dataset[0]
            else:
                self.dataset_name = test_dataset

        # 校验数据集名称合法性（阻断无效名称，基于配置文件的 all_dataset）
        if self.dataset_name not in self.valid_datasets:
            raise ValueError(
                f"无效数据集名称 {self.dataset_name}，仅支持配置文件 all_dataset 中定义的数据集：{self.valid_datasets}\n"
                f"提示：如需新增数据集，请直接在配置文件的 all_dataset 中添加名称"
            )

        # 加载成对图像路径（独立逻辑，不依赖父类）
        # 修改：接收4个返回值，包含 pair_id_list
        self.pair_image1_list, self.pair_image2_list, self.pair_label_list, self.pair_id_list = self.collect_pair_img_paths()

        # 初始化数据字典（仅包含成对数据所需键，新增 pair_id）
        self.data_dict = {
            'image1': self.pair_image1_list,
            'image2': self.pair_image2_list,
            'pair_label': self.pair_label_list,
            'pair_id': self.pair_id_list  # 新增：保存 pair_id 列表
        }

        # 若使用lmdb，初始化lmdb环境（按需启用，当前配置lmdb=False，可暂时注释）
        if self.lmdb:
            # 使用已校验的 dataset_name，避免无效路径
            lmdb_dataset_name = self.dataset_name if self.dataset_name not in FFpp_pool else 'FaceForensics++'
            lmdb_path = os.path.join(config['lmdb_dir'], f"{lmdb_dataset_name}_lmdb")
            self.env = lmdb.open(lmdb_path, create=False, subdir=True, readonly=True, lock=False)

    def collect_pair_img_paths(self):
        """
        从成对JSON中收集image1、image2的路径列表、对应标签和pair_id
        新增：支持加载 val 分支数据
        """
        pair_image1_list = []
        pair_image2_list = []
        pair_label_list = []
        pair_id_list = []  # 新增：保存pair_id列表

        # ========== 核心修改2：使用已校验的 self.dataset_name 加载JSON ==========
        json_path = os.path.join(self.config['dataset_json_folder'], f"{self.dataset_name}.json")

        if not os.path.exists(json_path):
            raise FileNotFoundError(f"成对JSON文件不存在：{json_path}")

        with open(json_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)

        # 提取对应mode（train/val/test）的数据
        root_key = list(json_data.keys())[0]
        for label_str in ['0', '1']:
            # 兼容JSON数据结构，避免键不存在错误
            if label_str not in json_data[root_key]:
                continue
            # 关键修改：支持 val 分支
            split_data = json_data[root_key][label_str].get(self.mode, {})
            for pair_id, sample_info in split_data.items():  # 遍历pair_id
                # 确保sample_info包含必要的键
                if 'image1' not in sample_info or 'image2' not in sample_info or 'label' not in sample_info:
                    continue
                pair_image1_list.append(sample_info['image1'])
                pair_image2_list.append(sample_info['image2'])
                pair_label_list.append(int(sample_info['label']))
                pair_id_list.append(pair_id)  # 新增：收集pair_id

        # 验证数据是否加载成功
        if len(pair_image1_list) == 0:
            raise ValueError(f"成对JSON中未加载到 {self.mode} 模式的数据，请检查JSON结构")

        # 只有训练模式才打乱数据，验证/测试模式保持有序（便于复现）
        if self.mode == 'train':
            # 打乱数据（保持成对对应关系，新增pair_id_list的打乱）
            shuffled = list(zip(pair_image1_list, pair_image2_list, pair_label_list, pair_id_list))
            random.shuffle(shuffled)
            pair_image1_list, pair_image2_list, pair_label_list, pair_id_list = zip(*shuffled)

        # 新增：返回pair_id_list
        return list(pair_image1_list), list(pair_image2_list), list(pair_label_list), list(pair_id_list)


    def __getitem__(self, index, no_norm=False):
        """
        重写获取数据方法，返回成对图像张量+缺失的路径/ID字段
        """
        # 获取成对图像路径、标签和pair_id
        image1_path = self.data_dict['image1'][index]
        image2_path = self.data_dict['image2'][index]
        label = self.pair_label_list[index]
        pair_id = self.data_dict['pair_id'][index]  # 新增：获取当前样本的pair_id

        # 处理图像1
        image1_tensor, _, _ = self._process_single_image(image1_path, no_norm)

        # 核心修改：分别获取 Python random 和 numpy random 的状态，封装为元组传递
        aug_seed = (
            random.getstate(),  # Python random 状态
            np.random.get_state()  # numpy random 状态（单独获取，格式合法）
        )

        # 处理图像2（保持数据增强种子一致，保证成对图像增强一致性）
        image2_tensor, _, _ = self._process_single_image(image2_path, no_norm, augmentation_seed=aug_seed)

        # 构建返回数据（新增 image1_path、image2_path、pair_id 字段）
        return {
            'image1': image1_tensor,
            'image2': image2_tensor,
            'label': torch.LongTensor([label])[0] if isinstance(label, int) else label,
            'image1_path': image1_path,  # 新增：返回图像1路径
            'image2_path': image2_path,  # 新增：返回图像2路径
            'pair_id': pair_id  # 新增：返回样本对ID
        }

    def _process_single_image(self, image_path, no_norm, augmentation_seed=None):
        """
        处理单张图像，返回张量、landmark、mask（兼容父类方法）
        """
        # 加载图像
        try:
            image = self.load_rgb(image_path)
        except Exception as e:
            print(f"加载图像失败 {image_path}：{e}")
            image = Image.new('RGB', (self.config['resolution'], self.config['resolution']))

        image = np.array(image)

        # 初始化landmark和mask（兼容父类）
        landmark = None
        mask = None
        mask_path = image_path.replace('frames', 'masks') if 'frames' in image_path else None
        landmark_path = image_path.replace('frames', 'landmarks').replace('.png',
                                                                          '.npy') if 'frames' in image_path else None

        if self.config.get('with_mask', False):
            mask = self.load_mask(mask_path)
        if self.config.get('with_landmark', False):
            landmark = self.load_landmark(landmark_path)

        # 核心修改：分别恢复 Python random 和 numpy random 的合法状态
        if augmentation_seed is not None:
            # 恢复 Python random 状态
            random.setstate(augmentation_seed[0])
            # 恢复 numpy random 状态（此时 augmentation_seed[1] 是 np.random.get_state() 返回的合法格式）
            np.random.set_state(augmentation_seed[1])

        if self.mode == 'train' and self.config.get('use_data_augmentation', True):
            image_trans, landmark_trans, mask_trans = self.data_aug(image, landmark, mask)
        else:
            image_trans, landmark_trans, mask_trans = deepcopy(image), deepcopy(landmark), deepcopy(mask)

        # 转为张量并归一化
        if not no_norm:
            image_trans = self.normalize(self.to_tensor(image_trans))
            if landmark_trans is not None:
                landmark_trans = torch.from_numpy(landmark_trans)
            if mask_trans is not None:
                mask_trans = torch.from_numpy(mask_trans)
        else:
            image_trans = self.to_tensor(image_trans)

        return image_trans, landmark_trans, mask_trans

    @staticmethod
    def collate_fn(batch):
        """
        重写collate_fn，拼接成对图像批次+新增的路径/ID字段
        """
        image1_list = []
        image2_list = []
        label_list = []
        image1_path_list = []  # 新增：批量整理图像1路径
        image2_path_list = []  # 新增：批量整理图像2路径
        pair_id_list = []  # 新增：批量整理pair_id

        for data_dict in batch:
            image1_list.append(data_dict['image1'])
            image2_list.append(data_dict['image2'])
            label_list.append(data_dict['label'])
            image1_path_list.append(data_dict['image1_path'])  # 新增：收集路径
            image2_path_list.append(data_dict['image2_path'])  # 新增：收集路径
            pair_id_list.append(data_dict['pair_id'])  # 新增：收集pair_id

        # 拼接张量
        image1_tensor = torch.stack(image1_list, dim=0)
        image2_tensor = torch.stack(image2_list, dim=0)
        label_tensor = torch.LongTensor(label_list)

        return {
            'image1': image1_tensor,
            'image2': image2_tensor,
            'label': label_tensor,
            'landmark': None,
            'mask': None,
            'image1_path': image1_path_list,  # 新增：返回批量路径列表
            'image2_path': image2_path_list,  # 新增：返回批量路径列表
            'pair_id': pair_id_list  # 新增：返回批量pair_id列表
        }

    def __len__(self):
        """
        返回数据集长度
        """
        return len(self.pair_image1_list)