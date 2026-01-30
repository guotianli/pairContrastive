import sys
import lmdb

sys.path.append('.')

import os
import math
import yaml
import glob
import json
from pathlib import Path

import numpy as np
from copy import deepcopy
import cv2
import random
from PIL import Image
from collections import defaultdict

import torch
from torch.autograd import Variable
from torch.utils.data import Dataset
from torchvision import transforms as T

import albumentations as A

from .albu import IsotropicResize

FFpp_pool = ['FaceForensics++', 'FaceShifter', 'DeepFakeDetection', 'FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT']


def all_in_pool(inputs, pool):
    for each in inputs:
        if each not in pool:
            return False
    return True


class DeepfakeAbstractBaseDataset(Dataset):
    """
    Abstract base class for all deepfake datasets.
    完整保留原有功能，新增 val 分支支持，适配 train/val/test 三分支 JSON 格式
    """

    def __init__(self, config=None, mode='train'):
        """Initializes the dataset object.

        Args:
            config (dict): A dictionary containing configuration parameters.
            mode (str): A string indicating the mode (train/val/test).

        Raises:
            NotImplementedError: If mode is not train/val/test.
        """

        # Set the configuration and mode
        self.config = config
        self.mode = mode
        self.compression = config['compression'] if 'compression' in config else 'c23'  # 兼容无 compression 配置
        self.frame_num = config['frame_num'][mode] if mode in config['frame_num'] else 1  # 兼容 val 分支 frame_num

        # Check if 'video_mode' exists in config, otherwise set video_level to False
        self.video_level = config.get('video_mode', False)
        self.clip_size = config.get('clip_size', None)
        self.lmdb = config.get('lmdb', False)

        # Dataset dictionary
        self.image_list = []
        self.label_list = []

        # 核心修复1：过滤无效数据集名称（避免出现 'M' 这类截断名称）
        valid_dataset_suffixes = ['MegaFaceLCR', 'MegaFaceIDI', 'MegaFaceFTM']

        def is_valid_dataset(ds_name):
            return any(ds_name.endswith(suffix) for suffix in valid_dataset_suffixes)

        # Set the dataset dictionary based on the mode (新增 val 分支支持，仅修复数据过滤)
        if mode == 'train':
            dataset_list = config['train_dataset']
            # 过滤无效数据集，仅保留合法的 MegaFace 系列
            dataset_list = [ds for ds in dataset_list if is_valid_dataset(ds)]
            if not dataset_list:
                raise ValueError("No valid train dataset found! Only support MegaFaceLCR/IDI/FTM.")

            # Training data should be collected together for training
            image_list, label_list = [], []
            for one_data in dataset_list:
                tmp_image, tmp_label, tmp_name = self.collect_img_and_label_for_one_dataset(one_data)
                image_list.extend(tmp_image)
                label_list.extend(tmp_label)
            if self.lmdb:
                if len(dataset_list) > 1:
                    if all_in_pool(dataset_list, FFpp_pool):
                        lmdb_path = os.path.join(config['lmdb_dir'], f"FaceForensics++_lmdb")
                        self.env = lmdb.open(lmdb_path, create=False, subdir=True, readonly=True, lock=False)
                    else:
                        raise ValueError('Training with multiple dataset and lmdb is not implemented yet.')
                else:
                    lmdb_path = os.path.join(config['lmdb_dir'],
                                             f"{dataset_list[0] if dataset_list[0] not in FFpp_pool else 'FaceForensics++'}_lmdb")
                    self.env = lmdb.open(lmdb_path, create=False, subdir=True, readonly=True, lock=False)
        elif mode == 'val':  # 新增 val 分支，逻辑与 test 一致（单独评估单个数据集）
            one_data = config['val_dataset'] if 'val_dataset' in config else config['test_dataset']
            # 过滤无效数据集
            if not is_valid_dataset(one_data):
                raise ValueError(f"Invalid val dataset: {one_data}! Only support MegaFaceLCR/IDI/FTM.")

            # Val dataset should be evaluated separately. So collect only one dataset each time
            image_list, label_list, name_list = self.collect_img_and_label_for_one_dataset(one_data)
            if self.lmdb:
                lmdb_path = os.path.join(config['lmdb_dir'],
                                         f"{one_data}_lmdb" if one_data not in FFpp_pool else 'FaceForensics++_lmdb')
                self.env = lmdb.open(lmdb_path, create=False, subdir=True, readonly=True, lock=False)
        elif mode == 'test':
            one_data = config['test_dataset']
            # 核心修复2：测试集同样过滤无效数据集，避免 'M' 这类错误名称
            if not is_valid_dataset(one_data):
                raise ValueError(f"Invalid test dataset: {one_data}! Only support MegaFaceLCR/IDI/FTM.")

            # Test dataset should be evaluated separately. So collect only one dataset each time
            image_list, label_list, name_list = self.collect_img_and_label_for_one_dataset(one_data)
            if self.lmdb:
                lmdb_path = os.path.join(config['lmdb_dir'],
                                         f"{one_data}_lmdb" if one_data not in FFpp_pool else 'FaceForensics++_lmdb')
                self.env = lmdb.open(lmdb_path, create=False, subdir=True, readonly=True, lock=False)
        else:
            raise NotImplementedError('Only train, val and test modes are supported.')

        assert len(image_list) != 0 and len(label_list) != 0, f"Collect nothing for {mode} mode!"
        self.image_list, self.label_list = image_list, label_list

        # Create a dictionary containing the image and label lists
        self.data_dict = {
            'image': self.image_list,
            'label': self.label_list,
        }

        self.transform = self.init_data_aug_method()

    def init_data_aug_method(self):
        """初始化数据增强，val/test 模式禁用部分强增强（保持原有逻辑，仅新增 val 判断）"""
        # val/test 模式禁用数据增强（仅保留尺寸调整）
        if self.mode in ['val', 'test'] and 'use_data_augmentation' in self.config:
            self.config['use_data_augmentation'] = False

        trans = A.Compose([
            A.HorizontalFlip(p=self.config['data_aug']['flip_prob'] if 'data_aug' in self.config else 0.0),
            A.Rotate(limit=self.config['data_aug']['rotate_limit'] if 'data_aug' in self.config else 0,
                     p=self.config['data_aug']['rotate_prob'] if 'data_aug' in self.config else 0.0),
            A.GaussianBlur(blur_limit=self.config['data_aug']['blur_limit'] if 'data_aug' in self.config else 0,
                           p=self.config['data_aug']['blur_prob'] if 'data_aug' in self.config else 0.0),
            A.OneOf([
                IsotropicResize(max_side=self.config['resolution'], interpolation_down=cv2.INTER_AREA,
                                interpolation_up=cv2.INTER_CUBIC),
                IsotropicResize(max_side=self.config['resolution'], interpolation_down=cv2.INTER_AREA,
                                interpolation_up=cv2.INTER_LINEAR),
                IsotropicResize(max_side=self.config['resolution'], interpolation_down=cv2.INTER_LINEAR,
                                interpolation_up=cv2.INTER_LINEAR),
            ], p=0 if self.config.get('with_landmark', False) else 1),
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=self.config['data_aug']['brightness_limit'] if 'data_aug' in self.config else 0.0,
                    contrast_limit=self.config['data_aug']['contrast_limit'] if 'data_aug' in self.config else 0.0),
                A.FancyPCA(),
                A.HueSaturationValue()
            ], p=0.5 if self.mode == 'train' else 0.0),
            A.ImageCompression(
                quality_lower=self.config['data_aug']['quality_lower'] if 'data_aug' in self.config else 90,
                quality_upper=self.config['data_aug']['quality_upper'] if 'data_aug' in self.config else 100,
                p=0.5 if self.mode == 'train' else 0.0)
        ],
            keypoint_params=A.KeypointParams(format='xy') if self.config.get('with_landmark', False) else None
        )
        return trans

    def rescale_landmarks(self, landmarks, original_size=256, new_size=224):
        scale_factor = new_size / original_size
        rescaled_landmarks = landmarks * scale_factor
        return rescaled_landmarks

    def collect_img_and_label_for_one_dataset(self, dataset_name: str):
        """Collects image and label lists.
        适配你的 JSON 格式（train/val/test 三分支，label 0/1 分组，无 compression 嵌套）

        Args:
            dataset_name (str): A list containing one dataset information. e.g., 'MegaFaceFTM'

        Returns:
            list: A list of image paths.
            list: A list of labels.
            list: A list of video names.

        Raises:
            ValueError: If image paths or labels are not found.
        """
        # Initialize the label and frame path lists
        label_list = []
        frame_path_list = []

        # Record video name for video-level metrics
        video_name_list = []

        # 核心修复3：强制校验数据集名称，避免无效名称传入
        valid_dataset_suffixes = ['MegaFaceLCR', 'MegaFaceIDI', 'MegaFaceFTM']
        if not any(dataset_name.endswith(suffix) for suffix in valid_dataset_suffixes):
            raise ValueError(f"Unsupported dataset name: {dataset_name}! Must be one of {valid_dataset_suffixes}.")

        # Try to get the dataset information from the JSON file
        json_folder = Path(self.config.get('dataset_json_folder', './'))
        json_path = json_folder / f"{dataset_name}.json"

        # 核心修复4：简化JSON路径校验，直接判断文件是否存在，不做多余替换（避免路径混乱）
        if not json_path.exists():
            raise FileNotFoundError(f"JSON file not found: {json_path}")

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                dataset_info = json.load(f)
        except Exception as e:
            print(f"JSON file load error: {e}")
            raise ValueError(f'dataset {dataset_name} not exist! Path: {json_path}')

        # 适配新 JSON 格式（你的数据集生成格式：dataset_name -> label 0/1 -> train/val/test）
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

        # 确认数据集顶级键存在
        if dataset_name not in dataset_info:
            # 核心修复5：兼容 JSON 顶级键与传入名称一致（你的生成逻辑中二者相同）
            raise KeyError(f"Dataset {dataset_name} not found in JSON file. Check JSON top-level key.")

        # 遍历 label 0/1（你的 JSON 格式）
        for label_key in dataset_info[dataset_name]:
            # 提取当前 mode 分支的数据（train/val/test）
            try:
                sub_dataset_info = dataset_info[dataset_name][label_key][self.mode]
            except KeyError:
                print(f"Warning: {self.mode} branch not found for label {label_key} in {dataset_name}, skip.")
                continue

            # 兼容旧 FFpp 数据集的 compression 嵌套（保持原有逻辑，仅对 FFpp 生效）
            if cp is None and dataset_name in ['FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT', 'FaceForensics++',
                                               'DeepFakeDetection', 'FaceShifter']:
                if isinstance(sub_dataset_info, dict) and self.compression in sub_dataset_info:
                    sub_dataset_info = sub_dataset_info[self.compression]
            elif cp == 'c40' and dataset_name in ['FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT', 'FaceForensics++',
                                                  'DeepFakeDetection', 'FaceShifter']:
                if isinstance(sub_dataset_info, dict) and 'c40' in sub_dataset_info:
                    sub_dataset_info = sub_dataset_info['c40']

            # 遍历样本对（你的 JSON 格式：pair_id -> 样本信息）
            for video_name, video_info in sub_dataset_info.items():
                # 核心修复：兼容 int/float label 转为 str，避免拼接错误
                video_label = video_info.get('label', label_key)
                video_label_str = str(video_label)
                unique_video_name = video_label_str + '_' + video_name

                # 映射标签到配置文件的 label_dict（保持原有逻辑，兜底默认标签映射）
                label_dict = self.config.get('label_dict', {0: 0, 1: 1})
                if video_label not in label_dict:
                    raise ValueError(
                        f'Label {video_label} is not found in the configuration file. Label dict: {label_dict}')
                label = label_dict[video_label]

                # 提取帧路径（兼容你的成对样本格式：单帧/多帧，保持原有逻辑）
                if 'frames' in video_info:
                    frame_paths = video_info['frames']
                else:
                    # 适配你的成对样本格式（image1/image2 作为帧路径）
                    frame_paths = [video_info.get('image1'), video_info.get('image2')]
                    frame_paths = [p for p in frame_paths if p is not None]

                if not frame_paths:
                    print(f"Warning: No frame paths found for {unique_video_name}, skip.")
                    continue

                # 排序帧路径（保持原有逻辑，仅对带数字后缀的路径生效）
                try:
                    if '\\' in frame_paths[0]:
                        frame_paths = sorted(frame_paths, key=lambda x: int(x.split('\\')[-1].split('.')[0]))
                    else:
                        frame_paths = sorted(frame_paths, key=lambda x: int(x.split('/')[-1].split('.')[0]))
                except (ValueError, IndexError):
                    # 非数字后缀路径不排序，直接使用原顺序
                    pass

                # 处理帧数量（保持原有逻辑：截断到 frame_num）
                total_frames = len(frame_paths)
                if self.frame_num < total_frames:
                    total_frames = self.frame_num
                    if self.video_level:
                        # Select clip_size continuous frames
                        start_frame = random.randint(0, total_frames - self.frame_num) if self.mode == 'train' else 0
                        frame_paths = frame_paths[start_frame:start_frame + self.frame_num]
                    else:
                        # Select self.frame_num frames evenly distributed throughout the video
                        step = max(1, total_frames // self.frame_num)  # 避免除零错误
                        frame_paths = [frame_paths[i] for i in range(0, total_frames, step)][:self.frame_num]

                # 视频级处理（保持原有逻辑，仅对 video_mode=True 生效）
                if self.video_level:
                    if self.clip_size is None:
                        raise ValueError('clip_size must be specified when video_level is True.')
                    # Check if the number of total frames is greater than or equal to clip_size
                    if total_frames >= self.clip_size:
                        # Initialize an empty list to store the selected continuous frames
                        selected_clips = []

                        # Calculate the number of clips to select
                        num_clips = total_frames // self.clip_size

                        if num_clips > 1:
                            # Calculate the step size between each clip
                            clip_step = (total_frames - self.clip_size) // (num_clips - 1)

                            # Select clip_size continuous frames from each part of the video
                            for i in range(num_clips):
                                # Ensure start_frame + self.clip_size - 1 does not exceed the index of the last frame
                                start_frame = random.randrange(i * clip_step, min((i + 1) * clip_step,
                                                                                  total_frames - self.clip_size + 1)) if self.mode == 'train' else i * clip_step
                                continuous_frames = frame_paths[start_frame:start_frame + self.clip_size]
                                assert len(
                                    continuous_frames) == self.clip_size, 'clip_size is not equal to the length of frame_path_list'
                                selected_clips.append(continuous_frames)

                        else:
                            start_frame = random.randrange(0,
                                                           total_frames - self.clip_size + 1) if self.mode == 'train' else 0
                            continuous_frames = frame_paths[start_frame:start_frame + self.clip_size]
                            assert len(
                                continuous_frames) == self.clip_size, 'clip_size is not equal to the length of frame_path_list'
                            selected_clips.append(continuous_frames)

                        # Append the list of selected clips and append the label
                        label_list.extend([label] * len(selected_clips))
                        frame_path_list.extend(selected_clips)
                        # video name save
                        video_name_list.extend([unique_video_name] * len(selected_clips))

                    else:
                        print(
                            f"Skipping video {unique_video_name} because it has less than clip_size ({self.clip_size}) frames ({total_frames}).")

                # 图像级处理（保持原有逻辑，默认生效）
                else:
                    # Extend the label and frame paths to the lists according to the number of frames
                    label_list.extend([label] * total_frames)
                    frame_path_list.extend(frame_paths)
                    # video name save
                    video_name_list.extend([unique_video_name] * total_frames)

        # 仅 train 模式打乱数据（val/test 保持有序，保证可复现，保持原有逻辑）
        if self.mode == 'train' and label_list and frame_path_list:
            shuffled = list(zip(label_list, frame_path_list, video_name_list))
            random.shuffle(shuffled)
            label_list, frame_path_list, video_name_list = zip(*shuffled)
        else:
            # 转为 tuple 保持格式一致，避免空列表报错
            label_list = tuple(label_list) if label_list else ()
            frame_path_list = tuple(frame_path_list) if frame_path_list else ()
            video_name_list = tuple(video_name_list) if video_name_list else ()

        return frame_path_list, label_list, video_name_list

    def load_rgb(self, file_path):
        """
        Load an RGB image from a file path and resize it to a specified resolution.
        完整保留原有逻辑，兼容绝对路径/相对路径
        """
        size = self.config['resolution']
        file_path = str(file_path)  # 兼容 Path 对象

        if not self.lmdb:
            if not os.path.exists(file_path):
                # 兜底：拼接 rgb_dir，保持原有逻辑
                if not file_path.startswith('.') and not file_path.startswith('/'):
                    file_path = os.path.join(self.config.get('rgb_dir', './'), file_path)
                if not os.path.exists(file_path):
                    raise FileNotFoundError(f"{file_path} does not exist")
            img = cv2.imread(file_path)
            if img is None:
                raise ValueError('Loaded image is None: {}'.format(file_path))
        elif self.lmdb:
            with self.env.begin(write=False) as txn:
                # transfer the path format from rgb-path to lmdb-key，保持原有逻辑
                if file_path.startswith('./'):
                    file_path = file_path.replace('./datasets\\', '')

                image_bin = txn.get(file_path.encode())
                if image_bin is None:
                    raise ValueError(f'Image not found in LMDB: {file_path}')
                image_buf = np.frombuffer(image_bin, dtype=np.uint8)
                img = cv2.imdecode(image_buf, cv2.IMREAD_COLOR)

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        return Image.fromarray(np.array(img, dtype=np.uint8))

    def load_mask(self, file_path):
        """
        Load a binary mask image from a file path and resize it to a specified resolution.
        完整保留原有逻辑
        """
        size = self.config['resolution']
        file_path = str(file_path) if file_path is not None else None

        if file_path is None:
            return np.zeros((size, size, 1))
        if not self.lmdb:
            if not os.path.exists(file_path):
                # 兜底：拼接 rgb_dir，保持原有逻辑
                if not file_path.startswith('.') and not file_path.startswith('/'):
                    file_path = os.path.join(self.config.get('rgb_dir', './'), file_path)
                if not os.path.exists(file_path):
                    return np.zeros((size, size, 1))
            mask = cv2.imread(file_path, 0)
            if mask is None:
                mask = np.zeros((size, size))
        else:
            with self.env.begin(write=False) as txn:
                # transfer the path format from rgb-path to lmdb-key，保持原有逻辑
                if file_path.startswith('./'):
                    file_path = file_path.replace('./datasets\\', '')

                image_bin = txn.get(file_path.encode())
                if image_bin is None:
                    mask = np.zeros((size, size, 3))
                else:
                    image_buf = np.frombuffer(image_bin, dtype=np.uint8)
                    mask = cv2.imdecode(image_buf, cv2.IMREAD_COLOR)

        mask = cv2.resize(mask, (size, size)) / 255
        mask = np.expand_dims(mask, axis=2)
        return np.float32(mask)

    def load_landmark(self, file_path):
        """
        Load 2D facial landmarks from a file path.
        完整保留原有逻辑
        """
        size = self.config['resolution']
        file_path = str(file_path) if file_path is not None else None

        if file_path is None:
            return np.zeros((81, 2))
        if not self.lmdb:
            if not os.path.exists(file_path):
                # 兜底：拼接 rgb_dir，保持原有逻辑
                if not file_path.startswith('.') and not file_path.startswith('/'):
                    file_path = os.path.join(self.config.get('rgb_dir', './'), file_path)
                if not os.path.exists(file_path):
                    return np.zeros((81, 2))
            landmark = np.load(file_path)
        else:
            with self.env.begin(write=False) as txn:
                # transfer the path format from rgb-path to lmdb-key，保持原有逻辑
                if file_path.startswith('./'):
                    file_path = file_path.replace('./datasets\\', '')
                binary = txn.get(file_path.encode())
                landmark = np.frombuffer(binary, dtype=np.uint32).reshape((81, 2))
                landmark = self.rescale_landmarks(np.float32(landmark), original_size=256,
                                                  new_size=size)
        return landmark

    def to_tensor(self, img):
        """
        Convert an image to a PyTorch tensor.
        """
        return T.ToTensor()(img)

    def normalize(self, img):
        """
        Normalize an image.
        """
        mean = self.config.get('mean', [0.485, 0.456, 0.406])
        std = self.config.get('std', [0.229, 0.224, 0.225])
        normalize = T.Normalize(mean=mean, std=std)
        return normalize(img)

    def data_aug(self, img, landmark=None, mask=None, augmentation_seed=None):
        """
        Apply data augmentation to an image, landmark, and mask.
        完整保留原有逻辑，val/test 模式禁用增强
        """
        # val/test 模式直接返回原始数据
        if self.mode in ['val', 'test']:
            return deepcopy(img), deepcopy(landmark), deepcopy(mask)

        # Set the seed for the random number generator
        if augmentation_seed is not None:
            random.seed(augmentation_seed)
            np.random.seed(augmentation_seed)

        # Create a dictionary of arguments
        kwargs = {'image': img}

        # Check if the landmark and mask are not None
        if landmark is not None:
            kwargs['keypoints'] = landmark
            kwargs['keypoint_params'] = A.KeypointParams(format='xy')
        if mask is not None:
            mask = mask.squeeze(2)
            if mask.max() > 0:
                kwargs['mask'] = mask

        # Apply data augmentation
        transformed = self.transform(**kwargs)

        # Get the augmented image, landmark, and mask
        augmented_img = transformed['image']
        augmented_landmark = transformed.get('keypoints')
        augmented_mask = transformed.get('mask', mask)

        # Convert the augmented landmark to a numpy array
        if augmented_landmark is not None:
            augmented_landmark = np.array(augmented_landmark)

        # Reset the seeds to ensure different transformations for different videos
        if augmentation_seed is not None:
            random.seed()
            np.random.seed()

        return augmented_img, augmented_landmark, augmented_mask

    def __getitem__(self, index, no_norm=False):
        """
        Returns the data point at the given index.
        完整保留原有逻辑，兼容 video/image 模式
        """
        # Get the image paths and label
        image_paths = self.data_dict['image'][index]
        label = self.data_dict['label'][index]

        if not isinstance(image_paths, list):
            image_paths = [image_paths]  # for the image-level IO, only one frame is used

        image_tensors = []
        landmark_tensors = []
        mask_tensors = []
        augmentation_seed = None

        for image_path in image_paths:
            # Initialize a new seed for data augmentation at the start of each video
            if self.video_level and image_path == image_paths[0]:
                augmentation_seed = random.randint(0, 2 ** 32 - 1) if self.mode == 'train' else 0

            # Get the mask and landmark paths
            mask_path = image_path.replace('frames', 'masks') if 'frames' in image_path else None
            landmark_path = image_path.replace('frames', 'landmarks').replace('.png',
                                                                              '.npy') if 'frames' in image_path else None

            # Load the image
            try:
                image = self.load_rgb(image_path)
            except Exception as e:
                # Skip this image and return the first one
                print(f"Error loading image at index {index}: {e}")
                return self.__getitem__(0, no_norm=no_norm)
            image = np.array(image)  # Convert to numpy array for data augmentation

            # Load mask and landmark (if needed)
            if self.config.get('with_mask', False) and mask_path is not None:
                mask = self.load_mask(mask_path)
            else:
                mask = None
            if self.config.get('with_landmark', False) and landmark_path is not None:
                landmarks = self.load_landmark(landmark_path)
            else:
                landmarks = None

            # Do Data Augmentation (仅 train 模式生效)
            if self.mode == 'train' and self.config.get('use_data_augmentation', False):
                image_trans, landmarks_trans, mask_trans = self.data_aug(image, landmarks, mask, augmentation_seed)
            else:
                image_trans, landmarks_trans, mask_trans = deepcopy(image), deepcopy(landmarks), deepcopy(mask)

            # To tensor and normalize
            if not no_norm:
                image_trans = self.normalize(self.to_tensor(image_trans))
                if self.config.get('with_landmark', False) and landmarks_trans is not None:
                    landmarks_trans = torch.from_numpy(landmarks_trans)
                if self.config.get('with_mask', False) and mask_trans is not None:
                    mask_trans = torch.from_numpy(mask_trans)

            image_tensors.append(image_trans)
            landmark_tensors.append(landmarks_trans)
            mask_tensors.append(mask_trans)

        if self.video_level:
            # Stack image tensors along a new dimension (time)
            image_tensors = torch.stack(image_tensors, dim=0)
            # Stack landmark and mask tensors along a new dimension (time)
            if not any(landmark is None or (isinstance(landmark, list) and None in landmark) for landmark in
                       landmark_tensors):
                landmark_tensors = torch.stack(landmark_tensors, dim=0)
            if not any(m is None or (isinstance(m, list) and None in m) for m in mask_tensors):
                mask_tensors = torch.stack(mask_tensors, dim=0)
        else:
            # Get the first image tensor
            image_tensors = image_tensors[0]
            # Get the first landmark and mask tensors
            if not any(landmark is None or (isinstance(landmark, list) and None in landmark) for landmark in
                       landmark_tensors):
                landmark_tensors = landmark_tensors[0]
            if not any(m is None or (isinstance(m, list) and None in m) for m in mask_tensors):
                mask_tensors = mask_tensors[0]

        return image_tensors, label, landmark_tensors, mask_tensors

    @staticmethod
    def collate_fn(batch):
        """
        Collate a batch of data points.
        完整保留原有逻辑
        """
        # Separate the image, label, landmark, and mask tensors
        images, labels, landmarks, masks = zip(*batch)

        # Stack the image, label, landmark, and mask tensors
        images = torch.stack(images, dim=0)
        labels = torch.LongTensor(labels)

        # Special case for landmarks and masks if they are None
        if not any(landmark is None or (isinstance(landmark, list) and None in landmark) for landmark in landmarks):
            landmarks = torch.stack(landmarks, dim=0)
        else:
            landmarks = None

        if not any(m is None or (isinstance(m, list) and None in m) for m in masks):
            masks = torch.stack(masks, dim=0)
        else:
            masks = None

        # Create a dictionary of the tensors
        data_dict = {}
        data_dict['image'] = images
        data_dict['label'] = labels
        data_dict['landmark'] = landmarks
        data_dict['mask'] = masks
        return data_dict

    def __len__(self):
        """
        Return the length of the dataset.
        完整保留原有逻辑
        """
        assert len(self.image_list) == len(self.label_list), 'Number of images and labels are not equal'
        return len(self.image_list)


if __name__ == "__main__":
    # 测试三分支加载
    with open('/data/home/zhiyuanyan/DeepfakeBench/training/config/detector/video_baseline.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # 补充 val 数据集配置（若配置文件中无）
    if 'val_dataset' not in config:
        config['val_dataset'] = config['test_dataset'][0] if isinstance(config['test_dataset'], list) else config[
            'test_dataset']

    # 过滤有效测试数据集（避免无效名称）
    valid_datasets = ['MegaFaceLCR', 'MegaFaceIDI', 'MegaFaceFTM']
    config['train_dataset'] = [ds for ds in config.get('train_dataset', []) if ds in valid_datasets]
    config['val_dataset'] = config['val_dataset'] if config['val_dataset'] in valid_datasets else valid_datasets[0]
    config['test_dataset'] = config['test_dataset'] if config['test_dataset'] in valid_datasets else valid_datasets[0]

    # 测试 train 分支
    print("=== Testing train mode ===")
    train_set = DeepfakeAbstractBaseDataset(
        config=config,
        mode='train',
    )
    train_data_loader = torch.utils.data.DataLoader(
        dataset=train_set,
        batch_size=config.get('train_batchSize', 4),
        shuffle=True,
        num_workers=0,
        collate_fn=train_set.collate_fn,
    )

    # 测试 val 分支
    print("\n=== Testing val mode ===")
    val_set = DeepfakeAbstractBaseDataset(
        config=config,
        mode='val',
    )
    val_data_loader = torch.utils.data.DataLoader(
        dataset=val_set,
        batch_size=config.get('test_batchSize', 4),
        shuffle=False,
        num_workers=0,
        collate_fn=val_set.collate_fn,
    )

    # 测试 test 分支
    print("\n=== Testing test mode ===")
    test_set = DeepfakeAbstractBaseDataset(
        config=config,
        mode='test',
    )
    test_data_loader = torch.utils.data.DataLoader(
        dataset=test_set,
        batch_size=config.get('test_batchSize', 4),
        shuffle=False,
        num_workers=0,
        collate_fn=test_set.collate_fn,
    )

    # 遍历批量数据（验证无报错）
    from tqdm import tqdm

    for mode, loader in zip(['train', 'val', 'test'], [train_data_loader, val_data_loader, test_data_loader]):
        print(f"\n=== Iterating {mode} loader ===")
        for iteration, batch in enumerate(tqdm(loader, total=min(5, len(loader)))):
            print(f"Batch {iteration}: Image shape = {batch['image'].shape}, Label shape = {batch['label'].shape}")
            if iteration >= 4:
                break