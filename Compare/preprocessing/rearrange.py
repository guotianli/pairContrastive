import os
import glob
import re
import cv2
import json
import yaml
import pandas as pd
import random
from pathlib import Path

# 从配置文件读取随机种子（优先用配置，兜底用42）
RANDOM_SEED = 42


def split_samples(sample_list, train_ratio=0.7, val_ratio=0.1):
    """
    将样本列表按比例划分为train/val/test（7:1:2）
    """
    random.shuffle(sample_list)
    total = len(sample_list)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_samples = sample_list[:train_end]
    val_samples = sample_list[train_end:val_end]
    test_samples = sample_list[val_end:]  # 剩下的20%作为测试集

    return train_samples, val_samples, test_samples


def generate_dataset_file(dataset_name, dataset_root_path, output_dir,  # 改参数名：output_file_path → output_dir
                          real_image_dir, split_ratio=[0.7, 0.1, 0.2],
                          compression_level='c23', perturbation='end_to_end'):
    """
    Description:
        - Generate a JSON file containing information about the specified datasets' videos and frames.
    Args:
        - dataset_name: 数据集名称（支持MegaFaceIDIDB/MegaFaceLCRDB/MegaFaceFTMDB）
        - dataset_root_path: 数据集根路径
        - output_dir: JSON输出目录（字符串，不再是dict）
        - real_image_dir: 真实图像目录（从配置文件读取）
        - split_ratio: 划分比例 [train, val, test]
        - compression_level: 压缩级别（仅FF++用）
        - perturbation: 扰动类型（仅DeeperForensics用）
    """
    dataset_dict = {}
    train_ratio, val_ratio, _ = split_ratio  # 解包比例

    # ====================== 新增：MegaFace系列数据集处理（核心适配） ======================
    if dataset_name in ['MegaFaceIDIDB', 'MegaFaceLCRDB', 'MegaFaceFTMDB']:
        # 1. 定义MegaFace各子集的伪造图像路径映射（可根据需要调整）
        fake_path_mapping = {
            'MegaFaceIDIDB': '/data/Btask/DeepfakeBench_new/datasets/IDInjection_processed',
            'MegaFaceLCRDB': '/data/Btask/DeepfakeBench_new/datasets/MegaFaceLCR/fake_processed',
            'MegaFaceFTMDB': '/data/Btask/DeepfakeBench_new/datasets/MegaFaceFTM/fake_processed'
        }
        # 2. 真实图像路径（从配置文件传入，不再硬编码）
        real_img_dir = real_image_dir

        # 校验真实图像目录是否存在
        if not os.path.exists(real_img_dir):
            raise FileNotFoundError(f"真实图像目录不存在：{real_img_dir}")

        # 3. 初始化JSON结构（和Celeb-DF完全一致：label→train/test/val→sample_name）
        dataset_dict[dataset_name] = {}
        real_label = f'{dataset_name}_real'
        fake_label = f'{dataset_name}_fake'

        # 初始化label下的train/test/val层级
        dataset_dict[dataset_name][real_label] = {'train': {}, 'val': {}, 'test': {}}
        dataset_dict[dataset_name][fake_label] = {'train': {}, 'val': {}, 'test': {}}

        # 4. 读取并划分真实图像
        real_img_paths = glob.glob(os.path.join(real_img_dir, '*.[pP][nN][gG]')) + \
                         glob.glob(os.path.join(real_img_dir, '*.[jJ][pP][gG]')) + \
                         glob.glob(os.path.join(real_img_dir, '*.[jJ][pP][eE][gG]'))

        # 过滤损坏图像
        real_img_paths = [p for p in real_img_paths if cv2.imread(p) is not None]

        # 校验真实图像数量
        if len(real_img_paths) == 0:
            raise ValueError(f"真实图像目录 {real_img_dir} 下无有效图像！")

        # 按7:1:2划分train/val/test
        real_train, real_val, real_test = split_samples(real_img_paths, train_ratio, val_ratio)

        # 填充真实图像到对应层级
        for img_path in real_train:
            sample_name = os.path.splitext(os.path.basename(img_path))[0]
            dataset_dict[dataset_name][real_label]['train'][sample_name] = {'label': real_label, 'frames': [img_path]}
        for img_path in real_val:
            sample_name = os.path.splitext(os.path.basename(img_path))[0]
            dataset_dict[dataset_name][real_label]['val'][sample_name] = {'label': real_label, 'frames': [img_path]}
        for img_path in real_test:
            sample_name = os.path.splitext(os.path.basename(img_path))[0]
            dataset_dict[dataset_name][real_label]['test'][sample_name] = {'label': real_label, 'frames': [img_path]}

        # 5. 读取并划分伪造图像
        fake_img_dir = fake_path_mapping[dataset_name]
        # 校验伪造图像目录是否存在
        if not os.path.exists(fake_img_dir):
            raise FileNotFoundError(f"伪造图像目录不存在：{fake_img_dir}")

        fake_img_paths = glob.glob(os.path.join(fake_img_dir, '*.[pP][nN][gG]')) + \
                         glob.glob(os.path.join(fake_img_dir, '*.[jJ][pP][gG]')) + \
                         glob.glob(os.path.join(fake_img_dir, '*.[jJ][pP][eE][gG]'))
        # 过滤损坏图像
        fake_img_paths = [p for p in fake_img_paths if cv2.imread(p) is not None]

        # 校验伪造图像数量
        if len(fake_img_paths) == 0:
            raise ValueError(f"伪造图像目录 {fake_img_dir} 下无有效图像！")

        # 按7:1:2划分train/val/test
        fake_train, fake_val, fake_test = split_samples(fake_img_paths, train_ratio, val_ratio)

        # 填充伪造图像到对应层级
        for img_path in fake_train:
            sample_name = os.path.splitext(os.path.basename(img_path))[0]
            dataset_dict[dataset_name][fake_label]['train'][sample_name] = {'label': fake_label, 'frames': [img_path]}
        for img_path in fake_val:
            sample_name = os.path.splitext(os.path.basename(img_path))[0]
            dataset_dict[dataset_name][fake_label]['val'][sample_name] = {'label': fake_label, 'frames': [img_path]}
        for img_path in fake_test:
            sample_name = os.path.splitext(os.path.basename(img_path))[0]
            dataset_dict[dataset_name][fake_label]['test'][sample_name] = {'label': fake_label, 'frames': [img_path]}

        # 打印统计信息
        print(f"\n✅ {dataset_name} JSON生成完成（适配abstract_dataset）:")
        print(f"  真实图像：训练{len(real_train)} | 验证{len(real_val)} | 测试{len(real_test)}")
        print(f"  伪造图像：训练{len(fake_train)} | 验证{len(fake_val)} | 测试{len(fake_test)}")

    # ====================== 原有数据集处理逻辑（完全保留） ======================
    elif dataset_name == 'FaceForensics++' or dataset_name == 'DeepFakeDetection' or dataset_name == 'FaceShifter':
        ff_dict = {
            'Deepfakes': 'FF-DF',
            'Face2Face': 'FF-F2F',
            'FaceSwap': 'FF-FS',
            'Real': 'FF-real',
            'DFD_Real': 'DFD_real',
            'NeuralTextures': 'FF-NT',
            'FaceShifter': 'FF-FH',
            'DeepFakeDetection': 'DFD_fake',
            'DeepFakeDetection_original': 'DFD_real',
        }
        dataset_path = os.path.join(dataset_root_path, 'FaceForensics++')

        with open(file=os.path.join(os.path.join(dataset_root_path, 'FaceForensics++', 'train.json')), mode='r') as f:
            train_json = json.load(f)
        with open(file=os.path.join(os.path.join(dataset_root_path, 'FaceForensics++', 'val.json')), mode='r') as f:
            val_json = json.load(f)
        with open(file=os.path.join(os.path.join(dataset_root_path, 'FaceForensics++', 'test.json')), mode='r') as f:
            test_json = json.load(f)

        video_to_mode = dict()
        for d1, d2 in train_json:
            video_to_mode[d1] = 'train'
            video_to_mode[d2] = 'train'
            video_to_mode[d1 + '_' + d2] = 'train'
            video_to_mode[d2 + '_' + d1] = 'train'
        for d1, d2 in val_json:
            video_to_mode[d1] = 'val'
            video_to_mode[d2] = 'val'
            video_to_mode[d1 + '_' + d2] = 'val'
            video_to_mode[d2 + '_' + d1] = 'val'
        for d1, d2 in test_json:
            video_to_mode[d1] = 'test'
            video_to_mode[d2] = 'test'
            video_to_mode[d1 + '_' + d2] = 'test'
            video_to_mode[d2 + '_' + d1] = 'test'

        if os.path.isdir(dataset_path) and os.path.isdir(os.path.join(dataset_path, 'original_sequences')):
            label = 'Real'
            dataset_dict['FaceForensics++'] = {}
            dataset_dict['FaceForensics++']['FF-real'] = {}
            dataset_dict['FaceForensics++']['DFD_real'] = {}

            dataset_dict['FaceForensics++']['FF-real']['train'] = {}
            dataset_dict['FaceForensics++']['FF-real']['test'] = {}
            dataset_dict['FaceForensics++']['FF-real']['val'] = {}
            for compression_level in os.scandir(os.path.join(dataset_path, 'original_sequences', 'youtube')):
                if compression_level.is_dir():
                    compression_level = compression_level.name
                    dataset_dict['FaceForensics++']['FF-real']['train'][compression_level] = {}
                    dataset_dict['FaceForensics++']['FF-real']['test'][compression_level] = {}
                    dataset_dict['FaceForensics++']['FF-real']['val'][compression_level] = {}

                for video_path in os.scandir(
                        os.path.join(dataset_path, 'original_sequences', 'youtube', compression_level, 'frames')):
                    if video_path.is_dir():
                        video_name = video_path.name
                        mode = video_to_mode[video_name]
                        frame_paths = [os.path.join(video_path, frame.name) for frame in os.scandir(video_path)]
                        dataset_dict['FaceForensics++']['FF-real'][mode][compression_level][video_name] = {
                            'label': ff_dict[label], 'frames': frame_paths}

            label = 'DFD_Real'
            dataset_dict['FaceForensics++']['DFD_real']['train'] = {}
            dataset_dict['FaceForensics++']['DFD_real']['test'] = {}
            dataset_dict['FaceForensics++']['DFD_real']['val'] = {}
            for compression_level in os.scandir(os.path.join(dataset_path, 'original_sequences', 'actors')):
                if compression_level.is_dir() and compression_level.name in ["c23", "c40", "raw"]:
                    compression_level = compression_level.name
                    dataset_dict['FaceForensics++']['DFD_real']['train'][compression_level] = {}
                    dataset_dict['FaceForensics++']['DFD_real']['test'][compression_level] = {}
                    dataset_dict['FaceForensics++']['DFD_real']['val'][compression_level] = {}
                for video_path in os.scandir(
                        os.path.join(dataset_path, 'original_sequences', 'actors', compression_level, 'frames')):
                    if video_path.is_dir():
                        video_name = video_path.name
                        frame_paths = [os.path.join(video_path, frame.name) for frame in os.scandir(video_path)]
                        dataset_dict['FaceForensics++']['DFD_real']['train'][compression_level][video_name] = {
                            'label': ff_dict[label], 'frames': frame_paths}
                        dataset_dict['FaceForensics++']['DFD_real']['test'][compression_level][video_name] = {
                            'label': ff_dict[label], 'frames': frame_paths}
                        dataset_dict['FaceForensics++']['DFD_real']['val'][compression_level][video_name] = {
                            'label': ff_dict[label], 'frames': frame_paths}

        if os.path.isdir(os.path.join(dataset_path, 'manipulated_sequences')):
            for label_dir in os.scandir(os.path.join(dataset_path, 'manipulated_sequences')):
                if label_dir.is_dir():
                    label = label_dir.name
                    dataset_dict['FaceForensics++'][ff_dict[label]] = {}
                    dataset_dict['FaceForensics++'][ff_dict[label]]['train'] = {}
                    dataset_dict['FaceForensics++'][ff_dict[label]]['test'] = {}
                    dataset_dict['FaceForensics++'][ff_dict[label]]['val'] = {}

                    for compression_level in os.scandir(os.path.join(dataset_path, 'manipulated_sequences', label)):
                        if compression_level.is_dir() and compression_level.name in ["c23", "c40", "raw"]:
                            compression_level = compression_level.name
                            dataset_dict['FaceForensics++'][ff_dict[label]]['train'][compression_level] = {}
                            dataset_dict['FaceForensics++'][ff_dict[label]]['test'][compression_level] = {}
                            dataset_dict['FaceForensics++'][ff_dict[label]]['val'][compression_level] = {}

                            for video_path in os.scandir(
                                    os.path.join(dataset_path, 'manipulated_sequences', label, compression_level,
                                                 'frames')):
                                if video_path.is_dir():
                                    video_name = video_path.name
                                    frame_paths = [os.path.join(video_path, frame.name) for frame in
                                                   os.scandir(video_path)]
                                    if label != 'FaceShifter':
                                        mask_paths = os.path.join(dataset_path, 'manipulated_sequences', label, 'c23',
                                                                  'masks', video_name)
                                        if os.path.exists(mask_paths):
                                            mask_frames_paths = [os.path.join(mask_paths, frame.name) for frame in
                                                                 os.scandir(mask_paths)]
                                        else:
                                            mask_frames_paths = []
                                        try:
                                            mode = video_to_mode[video_name]
                                            dataset_dict['FaceForensics++'][ff_dict[label]][mode][compression_level][
                                                video_name] = {'label': ff_dict[label], 'frames': frame_paths,
                                                               'masks': mask_frames_paths}
                                        except:
                                            dataset_dict['FaceForensics++'][ff_dict[label]]['train'][compression_level][
                                                video_name] = {'label': ff_dict[label], 'frames': frame_paths,
                                                               'masks': mask_frames_paths}
                                            dataset_dict['FaceForensics++'][ff_dict[label]]['val'][compression_level][
                                                video_name] = {'label': ff_dict[label], 'frames': frame_paths,
                                                               'masks': mask_frames_paths}
                                            dataset_dict['FaceForensics++'][ff_dict[label]]['test'][compression_level][
                                                video_name] = {'label': ff_dict[label], 'frames': frame_paths,
                                                               'masks': mask_frames_paths}
                                    else:
                                        mode = video_to_mode[video_name]
                                        dataset_dict['FaceForensics++'][ff_dict[label]][mode][compression_level][
                                            video_name] = {'label': ff_dict[label], 'frames': frame_paths}

        if dataset_name == 'FaceForensics++':
            del dataset_dict['FaceForensics++']['DFD_fake']
            del dataset_dict['FaceForensics++']['DFD_real']
            del dataset_dict['FaceForensics++']['FF-FH']
        elif dataset_name == 'DeepFakeDetection':
            if 'DFD_fake' in dataset_dict['FaceForensics++'] and 'DFD_real' in dataset_dict['FaceForensics++']:
                dataset_dict['DeepFakeDetection'] = {
                    'DFD_fake': dataset_dict['FaceForensics++']['DFD_fake'],
                    'DFD_real': dataset_dict['FaceForensics++']['DFD_real']
                }
                del dataset_dict['FaceForensics++']
        elif dataset_name == 'FaceShifter':
            if 'FF-FH' in dataset_dict['FaceForensics++'] and 'FF-real' in dataset_dict['FaceForensics++']:
                dataset_dict['FaceShifter'] = {
                    'FF-FH': dataset_dict['FaceForensics++']['FF-FH'],
                    'FF-real': dataset_dict['FaceForensics++']['FF-real']
                }
                del dataset_dict['FaceForensics++']
            else:
                raise ValueError('DeepfakeDetection dataset not found in FaceForensics++ dataset.')
        else:
            raise ValueError('Invalid dataset name: {}'.format(dataset_name))

        if dataset_name == 'FaceForensics++':
            for label, value in dataset_dict['FaceForensics++'].items():
                if label != 'FF-real':
                    json_file_path = os.path.join(output_dir, f'{label}.json')  # 修复路径拼接
                    with open(json_file_path, 'w') as f:
                        data = {label: {'FF-real': dataset_dict['FaceForensics++']['FF-real'],
                                        label: value,
                                        }}
                        json.dump(data, f)
                        print(f"Finish writing {label}.json")

    elif dataset_name == 'Celeb-DF-v1':
        dataset_path = os.path.join(dataset_root_path, dataset_name)
        dataset_dict[dataset_name] = {}
        for folder in os.scandir(dataset_path):
            if not os.path.isdir(folder):
                continue
            if folder.name in ['Celeb-real', 'YouTube-real']:
                label = 'CelebDFv1_real'
            else:
                label = 'CelebDFv1_fake'
            assert label in ['CelebDFv1_real', 'CelebDFv1_fake'], 'Invalid label: {}'.format(label)
            dataset_dict[dataset_name][label] = {}
            dataset_dict[dataset_name][label]['train'] = {}
            dataset_dict[dataset_name][label]['val'] = {}
            dataset_dict[dataset_name][label]['test'] = {}
            for video_path in os.scandir(os.path.join(dataset_path, folder.name, 'frames')):
                if video_path.is_dir():
                    video_name = video_path.name
                    frame_paths = [os.path.join(video_path, frame.name) for frame in os.scandir(video_path)]
                    dataset_dict[dataset_name][label]['train'][video_name] = {'label': label, 'frames': frame_paths}

        with open(os.path.join(dataset_root_path, dataset_name, 'List_of_testing_videos.txt'), 'r') as f:
            lines = f.readlines()
        for line in lines:
            if 'real' in line:
                label = 'CelebDFv1_real'
            elif 'synthesis' in line:
                label = 'CelebDFv1_fake'
            else:
                raise ValueError(f"wrong in processing vidname {dataset_name}: {line}")

            vidname = line.split('\n')[0].split('/')[-1].split('.mp4')[0]
            frame_paths = glob.glob(
                os.path.join(dataset_root_path, dataset_name, line.split(' ')[1].split('/')[0], 'frames', vidname,
                             '*png'))
            dataset_dict[dataset_name][label]['test'][vidname] = {'label': label, 'frames': frame_paths}
            dataset_dict[dataset_name][label]['val'][vidname] = {'label': label, 'frames': frame_paths}

    elif dataset_name == 'Celeb-DF-v2':
        dataset_path = os.path.join(dataset_root_path, dataset_name)
        dataset_dict[dataset_name] = {}
        for folder in os.scandir(dataset_path):
            if not os.path.isdir(folder):
                continue
            if folder.name in ['Celeb-real', 'YouTube-real']:
                label = 'CelebDFv2_real'
            else:
                label = 'CelebDFv2_fake'
            assert label in ['CelebDFv2_real', 'CelebDFv2_fake'], 'Invalid label: {}'.format(label)
            dataset_dict[dataset_name][label] = {}
            dataset_dict[dataset_name][label]['train'] = {}
            dataset_dict[dataset_name][label]['val'] = {}
            dataset_dict[dataset_name][label]['test'] = {}
            for video_path in os.scandir(os.path.join(dataset_path, folder.name, 'frames')):
                if video_path.is_dir():
                    video_name = video_path.name
                    frame_paths = [os.path.join(video_path, frame.name) for frame in os.scandir(video_path)]
                    dataset_dict[dataset_name][label]['train'][video_name] = {'label': label, 'frames': frame_paths}

        with open(os.path.join(dataset_root_path, dataset_name, 'List_of_testing_videos.txt'), 'r') as f:
            lines = f.readlines()
        for line in lines:
            if 'real' in line:
                label = 'CelebDFv2_real'
            elif 'synthesis' in line:
                label = 'CelebDFv2_fake'
            else:
                raise ValueError(f"wrong in processing vidname {dataset_name}: {line}")

            vidname = line.split('\n')[0].split('/')[-1].split('.mp4')[0]
            frame_paths = glob.glob(
                os.path.join(dataset_root_path, dataset_name, line.split(' ')[1].split('/')[0], 'frames', vidname,
                             '*png'))
            dataset_dict[dataset_name][label]['test'][vidname] = {'label': label, 'frames': frame_paths}
            dataset_dict[dataset_name][label]['val'][vidname] = {'label': label, 'frames': frame_paths}

    elif dataset_name == 'DFDCP':
        dataset_path = os.path.join(dataset_root_path, dataset_name)
        dataset_dict[dataset_name] = {'DFDCP_Real': {'train': {}, 'test': {}, 'val': {}},
                                      'DFDCP_FakeA': {'train': {}, 'test': {}, 'val': {}},
                                      'DFDCP_FakeB': {'train': {}, 'test': {}, 'val': {}}}
        with open(os.path.join(dataset_path, 'dataset.json'), 'r') as f:
            dataset_info = json.load(f)
        for dataset in dataset_info.keys():
            index = dataset.split('/')[0]
            vidname = dataset.split('/')[-1].split(".")[0]
            if Path(os.path.join(dataset_path, index, 'frames', vidname)).exists():
                frame_paths = glob.glob(os.path.join(dataset_path, index, 'frames', vidname, '*png'))
                if len(frame_paths) == 0:
                    continue
                label = dataset_info[dataset]['label']
                if label == 'real':
                    label = 'DFDCP_Real'
                elif label == 'fake' and index == 'method_A':
                    label = 'DFDCP_FakeA'
                elif label == 'fake' and index == 'method_B':
                    label = 'DFDCP_FakeB'
                else:
                    raise ValueError(f"wrong in processing vidname {dataset_name}: {line}")
                set_attr = dataset_info[dataset]['set']
                dataset_dict[dataset_name][label][set_attr][vidname] = {'label': label, 'frames': frame_paths}
        for label in ['DFDCP_Real', 'DFDCP_FakeA', 'DFDCP_FakeB']:
            dataset_dict[dataset_name][label]['val'] = dataset_dict[dataset_name][label]['test']

    elif dataset_name == 'DFDC':
        dataset_path = os.path.join(dataset_root_path, dataset_name)
        dataset_dict[dataset_name] = {'DFDC_Real': {'train': {}, 'test': {}, 'val': {}},
                                      'DFDC_Fake': {'train': {}, 'test': {}, 'val': {}}}
        for folder in os.scandir(dataset_path):
            if not os.path.isdir(folder):
                continue
            if folder.name in ['test']:
                df = pd.read_csv(os.path.join(dataset_path, folder.name, 'labels.csv'))
                labels = ['DFDC_Real', 'DFDC_Fake']
                for index, row in df.iterrows():
                    vidname = row['filename'].split('.mp4')[0]
                    label = labels[row['label']]
                    assert label in ['DFDC_Real', 'DFDC_Fake'], 'Invalid label: {}'.format(label)
                    frame_paths = glob.glob(os.path.join(dataset_path, folder.name, 'frames', vidname, '*png'))
                    if len(frame_paths) == 0:
                        continue
                    dataset_dict[dataset_name][label]['test'][vidname] = {'label': label, 'frames': frame_paths}
                    dataset_dict[dataset_name][label]['val'] = {'label': label, 'frames': frame_paths}

            elif folder.name in ['train']:
                num_file = 0
                for dfdc_train_part in os.scandir(os.path.join(dataset_path, folder.name)):
                    if not os.path.isdir(dfdc_train_part):
                        continue
                    num_file += 1
                    print('processing {}th file in 50 files.'.format(num_file))
                    with open(os.path.join(dfdc_train_part, 'metadata.json'), 'r') as f:
                        metadata = json.load(f)
                    for video_path in os.scandir(os.path.join(dfdc_train_part, 'frames')):
                        if video_path.is_dir():
                            video_name = video_path.name
                            label = metadata[video_name + ".mp4"]["label"]
                            assert label in ['REAL', 'FAKE'], 'Invalid label: {}'.format(label)
                            if label == 'REAL':
                                label = 'DFDC_Real'
                            else:
                                label = 'DFDC_Fake'
                            frame_paths = [os.path.join(video_path, frame.name) for frame in os.scandir(video_path)]
                            dataset_dict[dataset_name][label]['train'][video_name] = {'label': label,
                                                                                      'frames': frame_paths}
                            dataset_dict[dataset_name][label]['val'][video_name] = {'label': label,
                                                                                    'frames': frame_paths}

    elif dataset_name == 'DeeperForensics-1.0':
        with open(os.path.join(dataset_root_path, dataset_name, 'lists/splits/train.txt'), 'r') as f:
            train_txt = f.readlines()
            train_txt = [line.strip().split('.')[0] for line in train_txt]
        with open(os.path.join(dataset_root_path, dataset_name, 'lists/splits/test.txt'), 'r') as f:
            test_txt = f.readlines()
            test_txt = [line.strip().split('.')[0] for line in test_txt]
        with open(os.path.join(dataset_root_path, dataset_name, 'lists/splits/val.txt'), 'r') as f:
            val_txt = f.readlines()
            val_txt = [line.strip().split('.')[0] for line in val_txt]
        dataset_path = os.path.join(dataset_root_path, dataset_name)
        dataset_dict[dataset_name] = {'DF_real': {'train': {}, 'test': {}, 'val': {}},
                                      'DF_fake': {'train': {}, 'test': {}, 'val': {}}}
        if not Path(os.path.join(dataset_path, 'manipulated_videos', perturbation)).exists():
            raise ValueError(f"wrong in processing perturbation {perturbation} in manipulated_videos")
        print(f"processing perturbation {perturbation} in manipulated_videos")
        for video_path in os.scandir(os.path.join(dataset_path, 'manipulated_videos', perturbation, 'frames')):
            if video_path.is_dir():
                video_name = video_path.name
                if video_name in train_txt:
                    set_attr = 'train'
                elif video_name in test_txt:
                    set_attr = 'test'
                elif video_name in val_txt:
                    set_attr = 'val'
                else:
                    raise ValueError(f"wrong in processing vidname {dataset_name}: {line}")
                label = 'DF_fake'
                frame_paths = [os.path.join(video_path, frame.name) for frame in os.scandir(video_path)]
                for frame_path in frame_paths:
                    if cv2.imread(frame_path) is None:
                        frame_paths.remove(frame_path)
                dataset_dict[dataset_name][label][set_attr][video_name] = {'label': label, 'frames': frame_paths}
        for actor_path in os.scandir(os.path.join(dataset_path, 'source_videos')):
            print("actor", actor_path.name)
            if not os.path.isdir(actor_path):
                continue
            label = 'DF_real'
            video_paths = [os.path.join(actor_path, 'frames', video.name) for video in
                           os.scandir(os.path.join(actor_path, 'frames'))]
            for video_path in video_paths:
                video_name = video_path.split('/')[-1]
                frame_paths = [os.path.join(video_path, frame.name) for frame in os.scandir(video_path)]
                for frame_path in frame_paths:
                    if cv2.imread(frame_path) is None:
                        frame_paths.remove(frame_path)
                dataset_dict[dataset_name][label]['train'][video_name] = {'label': label, 'frames': frame_paths}
                dataset_dict[dataset_name][label]['test'][video_name] = {'label': label, 'frames': frame_paths}
                dataset_dict[dataset_name][label]['val'][video_name] = {'label': label, 'frames': frame_paths}

    elif dataset_name == 'UADFV':
        dataset_path = os.path.join(dataset_root_path, dataset_name)
        dataset_dict[dataset_name] = {'UADFV_Real': {'train': {}, 'test': {}, 'val': {}},
                                      'UADFV_Fake': {'train': {}, 'test': {}, 'val': {}}}
        for folder in os.scandir(dataset_path):
            if not os.path.isdir(folder):
                continue
            elif folder.name in ['fake']:
                for video_path in os.scandir(os.path.join(dataset_path, folder.name, 'frames')):
                    if video_path.is_dir():
                        video_name = video_path.name
                        label = 'UADFV_Fake'
                        frame_paths = [os.path.join(video_path, frame.name) for frame in os.scandir(video_path)]
                        dataset_dict[dataset_name][label]['train'][video_name] = {'label': label, 'frames': frame_paths}
                        dataset_dict[dataset_name][label]['test'][video_name] = {'label': label, 'frames': frame_paths}
                        dataset_dict[dataset_name][label]['val'][video_name] = {'label': label, 'frames': frame_paths}
            elif folder.name in ['real']:
                for video_path in os.scandir(os.path.join(dataset_path, folder.name, 'frames')):
                    if video_path.is_dir():
                        video_name = video_path.name
                        label = 'UADFV_Real'
                        frame_paths = [os.path.join(video_path, frame.name) for frame in os.scandir(video_path)]
                        dataset_dict[dataset_name][label]['train'][video_name] = {'label': label, 'frames': frame_paths}
                        dataset_dict[dataset_name][label]['test'][video_name] = {'label': label, 'frames': frame_paths}
                        dataset_dict[dataset_name][label]['val'][video_name] = {'label': label, 'frames': frame_paths}

    # 保存JSON文件（核心修复：变量名不冲突 + 确保路径是字符串）
    json_file_full_path = os.path.join(output_dir, dataset_name + '.json')  # 新变量名，避免冲突
    with open(json_file_full_path, 'w') as f:
        json.dump(dataset_dict, f, indent=4)
    print(f"\n✅ {dataset_name}.json 已保存到: {json_file_full_path}")


if __name__ == '__main__':
    # 加载配置文件
    yaml_path = './config.yaml'
    try:
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"配置文件不存在：{yaml_path}")
    except yaml.parser.ParserError as e:
        print("YAML解析错误:", e)
        exit(1)

    # 读取配置文件中的参数
    contrast_config = config.get('contrast', {})
    rearrange_config = config.get('rearrange', {})

    # 核心参数（从配置文件读取）
    real_image_dir = contrast_config.get('real_image_dir',
                                         '/data/Btask/DeepfakeBench_new/datasets/MegaFace/real_processed')
    split_ratio = contrast_config.get('split_ratio', [0.7, 0.1, 0.2])  # 7:1:2
    RANDOM_SEED = contrast_config.get('random_seed', 42)
    random.seed(RANDOM_SEED)  # 设置随机种子

    # rearrange参数（核心修复：读取default值，而非整个字典）
    dataset_root_path = rearrange_config.get('dataset_root_path', {}).get('default', '')  # 取default值
    output_dir = rearrange_config.get('output_file_path', {}).get('default',
                                                                  '/data/Btask/DeepfakeBench_new/preprocessing/dataset_json')  # 取default值
    comp = rearrange_config.get('comp', {}).get('default', 'c23')  # 取default值
    perturbation = rearrange_config.get('perturbation', {}).get('default', 'end_to_end')  # 取default值

    # 修正配置文件中的数据集名称拼写（统一为大写F）
    target_datasets = ['MegaFaceIDIDB', 'MegaFaceLCRDB', 'MegaFaceFTMDB']

    # 批量生成MegaFace系列JSON
    for ds_name in target_datasets:
        generate_dataset_file(
            dataset_name=ds_name,
            dataset_root_path=dataset_root_path,
            output_dir=output_dir,  # 传入字符串路径（目录）
            real_image_dir=real_image_dir,  # 传入配置文件的真实图像路径
            split_ratio=split_ratio,  # 传入7:1:2的划分比例
            compression_level=comp,
            perturbation=perturbation
        )