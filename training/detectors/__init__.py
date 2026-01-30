import os
import sys

current_file_path = os.path.abspath(__file__)
parent_dir = os.path.dirname(os.path.dirname(current_file_path))
project_root_dir = os.path.dirname(parent_dir)
sys.path.append(parent_dir)
sys.path.append(project_root_dir)

# 仅保留核心：检测器注册器（必须保留，用于加载/注册检测器）
from metrics.registry import DETECTOR

# 仅保留你需要的IID检测器（删除所有其他无关检测器导入）
from .iid_detector0123频域改进前 import IIDDetector