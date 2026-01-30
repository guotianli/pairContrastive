
import sys
import re  # 用于提取文件名中的数字（兼容复杂格式）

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

FFpp_pool = ['FaceForensics++', 'FaceShifter', 'DeepFakeDetection', 'FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT']  #


def all_in_pool(inputs, pool):
    for each in inputs:
        if each not in pool:
            return False
    return True


# 辅助函数：从文件名中提取数字（兼容含下划线/字符的格式）
def extract_numeric_from_filename(filename):
    """
    从文件名中提取所有连续数字并拼接，处理异常返回0
    示例：
    - "3840_15431_result.jpg" → 384015431
    - "abc123def456.png" → 123456
    - "no_numbers.jpg" → 0
    """
    try:
        numeric_parts = re.findall(r'\d+', filename)
        if not numeric_parts:
            return 0
        return int(''.join(numeric_parts))
    except (ValueError, TypeError, AttributeError):
        return 0


class DeepfakeAbstractBaseDataset(data.Dataset):
    """Abstract base class for all deepfake datasets."""

    def __init__(self, config=None, mode='train'):
        """Initializes the dataset object."""
        self.config = config
        self.mode = mode
        # 配置字段容错：避免KeyError
        self.compression = config.get('compression', 'c23')
        self.frame_num = config.get('frame_num', {}).get(mode, 1)

        self.video_level = config.get('video_mode', False)
        self.clip_size = config.get('clip_size', None)
        self.lmdb = config.get('lmdb', False)
        self.image_list = []
        self.label_list = []

        # 加载数据集
        if mode == 'train':
            dataset_list = config.get('train_dataset', [])
            image_list, label_list = [], []
            for one_data in dataset_list:
                tmp_image, tmp_label, tmp_name = self.collect_img_and_label_for_one_dataset(one_data)
                image_list.extend(tmp_image)
                label_list.extend(tmp_label)
            if self.lmdb:
                if len(dataset_list) > 1:
                    if all_in_pool(dataset_list, FFpp_pool):
                        lmdb_path = os.path.join(config.get('lmdb_dir', ''), "FaceForensics++_lmdb")
                        self.env = lmdb.open(lmdb_path, create=False, subdir=True, readonly=True, lock=False)
                    else:
                        raise ValueError('Training with multiple dataset and lmdb is not implemented yet.')
                else:
                    lmdb_name = dataset_list[0] if dataset_list[0] not in FFpp_pool else 'FaceForensics++'
                    lmdb_path = os.path.join(config.get('lmdb_dir', ''), f"{lmdb_name}_lmdb")
                    self.env = lmdb.open(lmdb_path, create=False, subdir=True, readonly=True, lock=False)
        elif mode == 'test':
            one_data = config.get('test_dataset', '')
            image_list, label_list, name_list = self.collect_img_and_label_for_one_dataset(one_data)
            if self.lmdb:
                lmdb_name = one_data if one_data not in FFpp_pool else 'FaceForensics++'
                lmdb_path = os.path.join(config.get('lmdb_dir', ''), f"{lmdb_name}_lmdb")
                self.env = lmdb.open(lmdb_path, create=False, subdir=True, readonly=True, lock=False)
        else:
            raise NotImplementedError('Only train and test modes are supported.')

        assert len(image_list) != 0 and len(label_list) != 0, f"Collect nothing for {mode} mode!"
        self.image_list, self.label_list = image_list, label_list

        self.data_dict = {
            'image': self.image_list,
            'label': self.label_list,
        }

        self.transform = self.init_data_aug_method()

    def init_data_aug_method(self):
        """初始化数据增强方法"""
        data_aug = self.config.get('data_aug', {})
        return A.Compose([
            A.HorizontalFlip(p=data_aug.get('flip_prob', 0.0)),
            A.Rotate(limit=data_aug.get('rotate_limit', 0), p=data_aug.get('rotate_prob', 0.0)),
            A.GaussianBlur(blur_limit=data_aug.get('blur_limit', 0), p=data_aug.get('blur_prob', 0.0)),
            A.OneOf([
                IsotropicResize(max_side=self.config.get('resolution', 256), interpolation_down=cv2.INTER_AREA,
                                interpolation_up=cv2.INTER_CUBIC),
                IsotropicResize(max_side=self.config.get('resolution', 256), interpolation_down=cv2.INTER_AREA,
                                interpolation_up=cv2.INTER_LINEAR),
                IsotropicResize(max_side=self.config.get('resolution', 256), interpolation_down=cv2.INTER_LINEAR,
                                interpolation_up=cv2.INTER_LINEAR),
            ], p=0 if self.config.get('with_landmark', False) else 1),
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=data_aug.get('brightness_limit', 0.0),
                                           contrast_limit=data_aug.get('contrast_limit', 0.0)),
                A.FancyPCA(),
                A.HueSaturationValue()
            ], p=0.5),
            A.ImageCompression(quality_lower=data_aug.get('quality_lower', 80),
                               quality_upper=data_aug.get('quality_upper', 100), p=0.5)
        ],
            keypoint_params=A.KeypointParams(format='xy') if self.config.get('with_landmark', False) else None
        )

    def rescale_landmarks(self, landmarks, original_size=256, new_size=224):
        """缩放人脸关键点"""
        scale_factor = new_size / original_size
        return landmarks * scale_factor

    def collect_img_and_label_for_one_dataset(self, dataset_name: str):
        """收集单个数据集的图像和标签"""
        label_list = []
        frame_path_list = []
        video_name_list = []

        # 加载JSON配置
        json_folder = self.config.get('dataset_json_folder', '')
        if not os.path.exists(json_folder):
            json_folder = json_folder.replace('/Youtu_Pangu_Security_Public', '/Youtu_Pangu_Security/public')
        try:
            json_path = os.path.join(json_folder, f"{dataset_name}.json")
            with open(json_path, 'r') as f:
                dataset_info = json.load(f)
        except Exception as e:
            print(f"加载JSON失败: {e}")
            raise ValueError(f'dataset {dataset_name} not exist!')

        # 处理压缩格式后缀
        cp = None
        if dataset_name == 'FaceForensics++_c40':
            dataset_name = 'FaceForensics++'
            cp = 'c40'
        elif dataset_name == 'FF-DF_c40':
            dataset_name = 'FF-DF'
            cp = 'c40'
        elif dataset_name == 'FF-F2F_c40':
            dataset_name = 'FF-F2F'
            cp = 'c40'
        elif dataset_name == 'FF-FS_c40':
            dataset_name = 'FF-FS'
            cp = 'c40'
        elif dataset_name == 'FF-NT_c40':
            dataset_name = 'FF-NT'
            cp = 'c40'

        # 定义FFpp相关数据集列表（修复未定义的above_list问题）
        ffpp_datasets = ['FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT', 'FaceForensics++',
                         'DeepFakeDetection', 'FaceShifter']

        # 遍历数据集标签
        for label in dataset_info.get(dataset_name, {}):
            sub_dataset_info = dataset_info[dataset_name][label].get(self.mode, {})
            # 处理FFpp系列的压缩格式（修复above_list错误）
            if cp is None and dataset_name in ffpp_datasets:
                sub_dataset_info = sub_dataset_info.get(self.compression, {})
            elif cp == 'c40' and dataset_name in ffpp_datasets:
                sub_dataset_info = sub_dataset_info.get('c40', {})

            # 遍历视频
            for video_name, video_info in sub_dataset_info.items():
                unique_video_name = f"{video_info['label']}_{video_name}"
                # 映射标签
                label_dict = self.config.get('label_dict', {})
                if video_info['label'] not in label_dict:
                    raise ValueError(f'Label {video_info["label"]} not in config!')
                label = label_dict[video_info['label']]
                frame_paths = video_info.get('frames', [])

                # 排序帧路径（兼容复杂文件名）
                if frame_paths and len(frame_paths) > 0:
                    if '\\' in frame_paths[0]:
                        frame_paths = sorted(
                            frame_paths,
                            key=lambda x: extract_numeric_from_filename(x.split('\\')[-1].split('.')[0])
                        )
                    else:
                        frame_paths = sorted(
                            frame_paths,
                            key=lambda x: extract_numeric_from_filename(x.split('/')[-1].split('.')[0])
                        )

                # 截取指定数量的帧
                total_frames = len(frame_paths)
                if self.frame_num < total_frames:
                    total_frames = self.frame_num
                    if self.video_level:
                        start_frame = random.randint(0, total_frames - self.frame_num) if self.mode == 'train' else 0
                        frame_paths = frame_paths[start_frame:start_frame + self.frame_num]
                    else:
                        step = total_frames // self.frame_num
                        frame_paths = [frame_paths[i] for i in range(0, total_frames, step)][:self.frame_num]

                # 视频级裁剪（clip）
                if self.video_level:
                    if self.clip_size is None:
                        raise ValueError('clip_size must be specified when video_level is True.')
                    if total_frames >= self.clip_size:
                        selected_clips = []
                        num_clips = total_frames // self.clip_size
                        if num_clips > 1:
                            clip_step = (total_frames - self.clip_size) // (num_clips - 1)
                            for i in range(num_clips):
                                start_frame = random.randrange(i * clip_step, min((i + 1) * clip_step,
                                                                                  total_frames - self.clip_size + 1)) if self.mode == 'train' else i * clip_step
                                continuous_frames = frame_paths[start_frame:start_frame + self.clip_size]
                                assert len(continuous_frames) == self.clip_size, 'clip_size mismatch'
                                selected_clips.append(continuous_frames)
                        else:
                            start_frame = random.randrange(0,
                                                           total_frames - self.clip_size + 1) if self.mode == 'train' else 0
                            continuous_frames = frame_paths[start_frame:start_frame + self.clip_size]
                            assert len(continuous_frames) == self.clip_size, 'clip_size mismatch'
                            selected_clips.append(continuous_frames)
                        label_list.extend([label] * len(selected_clips))
                        frame_path_list.extend(selected_clips)
                        video_name_list.extend([unique_video_name] * len(selected_clips))
                    else:
                        print(f"Skipping video {unique_video_name}: frames < clip_size")
                else:
                    label_list.extend([label] * total_frames)
                    frame_path_list.extend(frame_paths)
                    video_name_list.extend([unique_video_name] * total_frames)

        # 打乱数据
        shuffled = list(zip(label_list, frame_path_list, video_name_list))
        random.shuffle(shuffled)
        label_list, frame_path_list, video_name_list = zip(*shuffled)
        return frame_path_list, label_list, video_name_list

    def load_rgb(self, file_path):
        """加载RGB图像（修复路径拼接）"""
        size = self.config.get('resolution', 256)
        try:
            if not self.lmdb:
                # 拼接绝对路径
                rgb_dir = self.config.get('rgb_dir', '')
                if not file_path.startswith(('/', '\\')) and rgb_dir:
                    file_path = os.path.join(rgb_dir, file_path)
                # 验证路径存在
                if not os.path.exists(file_path):
                    raise FileNotFoundError(f"图像路径不存在: {file_path}")
                img = cv2.imread(file_path)
                if img is None:
                    raise ValueError(f'图像加载失败: {file_path}')
            else:
                with self.env.begin(write=False) as txn:
                    if file_path.startswith('.'):
                        file_path = file_path.replace('./datasets\\', '')
                    image_bin = txn.get(file_path.encode())
                    if image_bin is None:
                        raise ValueError(f"LMDB中无该文件: {file_path}")
                    image_buf = np.frombuffer(image_bin, dtype=np.uint8)
                    img = cv2.imdecode(image_buf, cv2.IMREAD_COLOR)
            # 转换色彩空间并缩放
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
            return Image.fromarray(np.array(img, dtype=np.uint8))
        except Exception as e:
            print(f"[ERROR] load_rgb失败: {str(e)}")
            raise

    def load_mask(self, file_path):
        """加载mask图像（修复路径拼接）"""
        size = self.config.get('resolution', 256)
        if file_path is None:
            return np.zeros((size, size, 1))
        try:
            if not self.lmdb:
                rgb_dir = self.config.get('rgb_dir', '')
                if not file_path.startswith(('/', '\\')) and rgb_dir:
                    file_path = os.path.join(rgb_dir, file_path)
                if os.path.exists(file_path):
                    mask = cv2.imread(file_path, 0)
                    if mask is None:
                        mask = np.zeros((size, size))
                else:
                    return np.zeros((size, size, 1))
            else:
                with self.env.begin(write=False) as txn:
                    if file_path.startswith('.'):
                        file_path = file_path.replace('./datasets\\', '')
                    image_bin = txn.get(file_path.encode())
                    if image_bin is None:
                        mask = np.zeros((size, size, 3))
                    else:
                        image_buf = np.frombuffer(image_bin, dtype=np.uint8)
                        mask = cv2.imdecode(image_buf, cv2.IMREAD_COLOR)
            mask = cv2.resize(mask, (size, size)) / 255
            return np.expand_dims(mask, axis=2).astype(np.float32)
        except Exception as e:
            print(f"[ERROR] load_mask失败: {str(e)}")
            return np.zeros((size, size, 1)).astype(np.float32)

    def load_landmark(self, file_path):
        """加载人脸关键点（修复路径拼接）"""
        size = self.config.get('resolution', 256)
        if file_path is None:
            return np.zeros((81, 2))
        try:
            if not self.lmdb:
                rgb_dir = self.config.get('rgb_dir', '')
                if not file_path.startswith(('/', '\\')) and rgb_dir:
                    file_path = os.path.join(rgb_dir, file_path)
                if os.path.exists(file_path):
                    landmark = np.load(file_path)
                else:
                    return np.zeros((81, 2))
            else:
                with self.env.begin(write=False) as txn:
                    if file_path.startswith('.'):
                        file_path = file_path.replace('./datasets\\', '')
                    binary = txn.get(file_path.encode())
                    if binary is None:
                        return np.zeros((81, 2))
                    landmark = np.frombuffer(binary, dtype=np.uint32).reshape((81, 2))
                    landmark = self.rescale_landmarks(np.float32(landmark), original_size=256, new_size=size)
            return landmark
        except Exception as e:
            print(f"[ERROR] load_landmark失败: {str(e)}")
            return np.zeros((81, 2))

    def to_tensor(self, img):
        """转换为Tensor"""
        return T.ToTensor()(img)

    def normalize(self, img):
        """归一化（容错配置）"""
        mean = self.config.get('mean', [0.485, 0.456, 0.406])
        std = self.config.get('std', [0.229, 0.224, 0.225])
        normalize = T.Normalize(mean=mean, std=std)
        return normalize(img)

    def data_aug(self, img, landmark=None, mask=None, augmentation_seed=None):
        """数据增强"""
        if augmentation_seed is not None:
            random.seed(augmentation_seed)
            np.random.seed(augmentation_seed)

        kwargs = {'image': img}
        if landmark is not None:
            kwargs['keypoints'] = landmark
            kwargs['keypoint_params'] = A.KeypointParams(format='xy')
        if mask is not None:
            mask = mask.squeeze(2)
            if mask.max() > 0:
                kwargs['mask'] = mask

        transformed = self.transform(**kwargs)
        augmented_img = transformed['image']
        augmented_landmark = np.array(transformed.get('keypoints')) if transformed.get('keypoints') else None
        augmented_mask = transformed.get('mask', mask)

        if augmentation_seed is not None:
            random.seed()
            np.random.seed()

        return augmented_img, augmented_landmark, augmented_mask

    def __getitem__(self, index, no_norm=False):
        """获取单个数据样本"""
        try:
            image_paths = self.data_dict['image'][index]
            label = self.data_dict['label'][index]
        except IndexError:
            print(f"索引{index}超出范围，使用索引0")
            return self.__getitem__(0)

        if not isinstance(image_paths, list):
            image_paths = [image_paths]

        image_tensors = []
        landmark_tensors = []
        mask_tensors = []
        augmentation_seed = None

        for image_path in image_paths:
            if self.video_level and image_path == image_paths[0]:
                augmentation_seed = random.randint(0, 2 ** 32 - 1)

            # 构造mask和landmark路径
            mask_path = image_path.replace('frames', 'masks')
            landmark_path = image_path.replace('frames', 'landmarks').replace('.png', '.npy')

            # 加载图像
            try:
                image = self.load_rgb(image_path)
            except Exception as e:
                print(f"加载图像失败（索引{index}）: {e}")
                return self.__getitem__(0)
            image = np.array(image)

            # 加载mask和关键点
            mask = self.load_mask(mask_path) if self.config.get('with_mask', False) else None
            landmarks = self.load_landmark(landmark_path) if self.config.get('with_landmark', False) else None

            # 数据增强
            if self.mode == 'train' and self.config.get('use_data_augmentation', False):
                image_trans, landmarks_trans, mask_trans = self.data_aug(image, landmarks, mask, augmentation_seed)
            else:
                image_trans, landmarks_trans, mask_trans = deepcopy(image), deepcopy(landmarks), deepcopy(mask)

            # 转换为Tensor并归一化
            if not no_norm:
                image_trans = self.normalize(self.to_tensor(image_trans))
                if self.config.get('with_landmark', False) and landmarks_trans is not None:
                    landmarks_trans = torch.from_numpy(landmarks_trans)
                if self.config.get('with_mask', False) and mask_trans is not None:
                    mask_trans = torch.from_numpy(mask_trans)

            image_tensors.append(image_trans)
            landmark_tensors.append(landmarks_trans)
            mask_tensors.append(mask_trans)

        # 视频级数据堆叠
        if self.video_level:
            image_tensors = torch.stack(image_tensors, dim=0)
            landmark_tensors = torch.stack(landmark_tensors, dim=0) if (
                        landmark_tensors and all(l is not None for l in landmark_tensors)) else None
            mask_tensors = torch.stack(mask_tensors, dim=0) if (
                        mask_tensors and all(m is not None for m in mask_tensors)) else None
        else:
            image_tensors = image_tensors[0] if image_tensors else torch.zeros(3, size, size)
            landmark_tensors = landmark_tensors[0] if (landmark_tensors and landmark_tensors[0] is not None) else None
            mask_tensors = mask_tensors[0] if (mask_tensors and mask_tensors[0] is not None) else None

        return image_tensors, label, landmark_tensors, mask_tensors

    @staticmethod
    def collate_fn(batch):
        """数据批处理"""
        images, labels, landmarks, masks = zip(*batch)
        images = torch.stack(images, dim=0)
        labels = torch.LongTensor(labels)

        # 处理关键点和mask
        if landmarks and all(l is not None for l in landmarks):
            landmarks = torch.stack(landmarks, dim=0)
        else:
            landmarks = None
        if masks and all(m is not None for m in masks):
            masks = torch.stack(masks, dim=0)
        else:
            masks = None

        return {
            'image': images,
            'label': labels,
            'landmark': landmarks,
            'mask': masks
        }

    def __len__(self):
        """数据集长度"""
        assert len(self.image_list) == len(self.label_list), '图像和标签数量不匹配'
        return len(self.image_list)


if __name__ == "__main__":
    # 测试代码
    with open('/data/home/zhiyuanyan/DeepfakeBench/training/config/detector/video_baseline.yaml', 'r') as f:
        config = yaml.safe_load(f)
    train_set = DeepfakeAbstractBaseDataset(
        config=config,
        mode='train',
    )
    train_data_loader = torch.utils.data.DataLoader(
        dataset=train_set,
        batch_size=config.get('train_batchSize', 8),
        shuffle=True,
        num_workers=0,
        collate_fn=train_set.collate_fn,
    )
    from tqdm import tqdm

    for iteration, batch in enumerate(tqdm(train_data_loader)):
        # 测试迭代
        if iteration > 10:
            break