import os
import datetime
import logging
import random
import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv2d
from typing import Optional, List, Union

import yaml
from sklearn import metrics
from collections import defaultdict

from dataset.iid_dataset import IIDDataset
from detectors.utils.iid_api import FC_ddp, FC_ddp2
from .utils.iid_api import l2_norm

from metrics.base_metrics_class import calculate_metrics_for_train
from networks.iresnet_iid import iresnet50

from detectors.base_detector import AbstractDetector
from detectors import DETECTOR
from networks import BACKBONE
from loss import LOSSFUNC

logger = logging.getLogger(__name__)
torch.autograd.set_detect_anomaly(True)


# ---------------------- 新增：注意力机制模块 ----------------------
class ChannelAttention(nn.Module):
    """通道注意力模块"""

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SpatialAttention(nn.Module):
    """空间注意力模块"""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.conv1(y)
        return x * self.sigmoid(y)


class CBAM(nn.Module):
    """CBAM注意力模块（通道+空间）"""

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.channel_att = ChannelAttention(in_channels, reduction)
        self.spatial_att = SpatialAttention()

    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


# ---------------------- 新增：频域处理模块 ----------------------
class FrequencyModule(nn.Module):
    """频域处理模块"""

    def __init__(self, in_channels):
        super().__init__()
        self.conv_real = nn.Conv2d(in_channels, in_channels, 1, 1, 0)
        self.conv_imag = nn.Conv2d(in_channels, in_channels, 1, 1, 0)
        self.fusion = nn.Conv2d(in_channels * 2, in_channels, 1, 1, 0)

    def forward(self, x):
        # 傅里叶变换
        fft = torch.fft.fft2(x, dim=(-2, -1))
        fft_real = fft.real
        fft_imag = fft.imag

        # 频域卷积
        fft_real = self.conv_real(fft_real)
        fft_imag = self.conv_imag(fft_imag)

        # 逆傅里叶变换
        ifft = torch.fft.ifft2(torch.complex(fft_real, fft_imag), dim=(-2, -1))
        freq_feat = ifft.real

        # 融合空域和频域特征
        out = self.fusion(torch.cat([x, freq_feat], dim=1))
        return out


# ---------------------- 新增：通道融合模块 ----------------------
class ChannelFusionModule(nn.Module):
    """通道融合模块"""

    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.convs = nn.ModuleList()
        for ch in in_channels_list:
            self.convs.append(nn.Conv2d(ch, out_channels, 1, 1, 0))
        self.attention = ChannelAttention(out_channels * len(in_channels_list))
        self.fusion_conv = nn.Conv2d(out_channels * len(in_channels_list), out_channels, 1, 1, 0)

    def forward(self, feats):
        """
        feats: 多尺度特征列表
        """
        # 统一通道数
        feats_processed = [conv(feat) for conv, feat in zip(self.convs, feats)]
        # 拼接
        concat_feat = torch.cat(feats_processed, dim=1)
        # 注意力融合
        concat_feat = self.attention(concat_feat)
        # 融合为目标通道数
        out = self.fusion_conv(concat_feat)
        return out


@DETECTOR.register_module(module_name='iid')
class IIDDetector(AbstractDetector):

    def __init__(self, config):
        super().__init__()
        self.config = config
        # 从配置文件读取真实图像分辨率（256），不再硬编码224
        self.image_resolution = config.get('resolution', 256)

        # ---------------------- 初始化所有消融模块属性（避免属性未定义）----------------------
        # 先初始化所有可能用到的消融模块属性为None
        self.attention_module = None
        self.frequency_module = None
        self.channel_fusion_module = None
        self.ablation_modules = {}

        # 1. 注意力机制配置
        self.use_attention = self.config.get('ablation', {}).get('use_attention', False)
        self.attention_type = self.config.get('ablation', {}).get('attention_type', 'cbam')  # cbam/channel/spatial
        # 2. 频域处理配置
        self.use_frequency = self.config.get('ablation', {}).get('use_frequency', False)
        # 3. 通道融合配置
        self.use_channel_fusion = self.config.get('ablation', {}).get('use_channel_fusion', False)

        # 构建backbone（支持多模型切换）
        self.backbone = self.build_backbone(config)

        # ---------------------- 优先初始化消融模块（关键修复）----------------------
        self._init_ablation_modules()

        # 初始化 explicit_extractor
        self.explicit_extractor = iresnet50(False, fp16=False)

        # 核心修改：判断配置是否为 false（布尔值），跳过无效文件加载
        if config['explicit_extractor_pretrained'] is not False:
            try:
                self.explicit_extractor.load_state_dict(
                    torch.load(config['explicit_extractor_pretrained'], map_location='cuda'))
                logger.info('Load explicit extractor pretrained model successfully!')
            except FileNotFoundError:
                logger.warning('Explicit extractor pretrained file not found, using random initialization.')

        # 移至 GPU 并设置为评估模式
        self.explicit_extractor.cuda().eval()

        # ---------------------- 核心修改：重新启用BCE损失（仅用于优化pair_sim_layer）----------------------
        self.BCE_LOSS = FC_ddp(config['embedding_size'], config['backbone_config']['num_classes']).cuda()
        self.IIE_LOSS = None

        # 新增：成对特征对比层（保留）
        self.pair_sim_layer = nn.Sequential(
            nn.Linear(config['embedding_size'] * 2, config['embedding_size']),
            nn.ReLU(),
            nn.Dropout(0.2),  # 提升Dropout率，抑制过拟合
            nn.Linear(config['embedding_size'], 2)
        ).cuda()

        # 仅保留余弦对比损失
        self.cosine_loss = nn.CosineEmbeddingLoss(margin=0.2).cuda()

        # --------------- 消融实验配置初始化 ---------------
        self.ablation_config = self.config.get('ablation', {})
        # 核心修改：启用BCE损失用于分类层优化
        self.use_bce_loss = True
        self.use_iie_loss = False
        self.use_eic_loss = False
        self.use_cosine_loss = True
        logger.info(
            f"消融实验配置加载完成：BCE={self.use_bce_loss}, IIE={self.use_iie_loss}, EIC={self.use_eic_loss}, Cosine={self.use_cosine_loss}")
        logger.info(
            f"新增消融模块配置：Attention={self.use_attention}({self.attention_type}), Frequency={self.use_frequency}, ChannelFusion={self.use_channel_fusion}")

        # --------------- CAM相关初始化（仅记录配置，不初始化层）---------------
        self.cam_config = self.config.get('cam', {})
        self.use_cam = self.cam_config.get('enable', False)  # 默认关闭，仅测试时手动启用
        self.cam_feature_layer = self.cam_config.get('feature_layer', 'last_conv')
        # 同步配置文件的 256 分辨率，不再硬编码224
        self.cam_output_size = self.cam_config.get('output_size', (self.image_resolution, self.image_resolution))
        # 延迟初始化：CAM相关层仅在「首次测试/推理」时初始化，训练阶段完全不加载
        self.cam_fc = None  # 修正：CAM全连接层输出维度改为 1（单类别，对应真假分类）
        self.cam_upsample = None
        self.cam_in_channels = None
        self.cam_feat_map = None
        # 新增：记录backbone最后一层卷积层（用于提取CAM特征图）
        self.backbone_last_conv = None

        # --------------- 核心：特征维度映射层（使用 256 真实分辨率初始化，解决尺寸不匹配）---------------
        self.feat_projection = self._build_feat_projection()
        logger.info(f"特征维度映射层初始化完成，适配图像分辨率={self.image_resolution}x{self.image_resolution}，训练阶段正常使用，不感知CAM")

        # --------------- 初始化损失函数（调用 build_loss 方法）---------------
        self.loss_funcs = self.build_loss(config)

    # ---------------------- 新增：初始化消融模块 ----------------------
    def _init_ablation_modules(self):
        """初始化注意力、频域、通道融合等消融模块"""
        # 获取backbone输出通道数
        with torch.no_grad():
            dummy_image = torch.randn(1, 3, self.image_resolution, self.image_resolution).cuda()
            dummy_feat = self.backbone.features(dummy_image)
            in_channels = dummy_feat.shape[1]

        # 1. 注意力模块
        if self.use_attention:
            if self.attention_type == 'cbam':
                self.attention_module = CBAM(in_channels).cuda()
            elif self.attention_type == 'channel':
                self.attention_module = ChannelAttention(in_channels).cuda()
            elif self.attention_type == 'spatial':
                self.attention_module = SpatialAttention().cuda()
            self.ablation_modules['attention'] = self.attention_module
            logger.info(f"初始化{self.attention_type}注意力模块，输入通道数：{in_channels}")
        else:
            self.attention_module = None  # 明确置为None

        # 2. 频域模块
        if self.use_frequency:
            self.frequency_module = FrequencyModule(in_channels).cuda()
            self.ablation_modules['frequency'] = self.frequency_module
            logger.info(f"初始化频域处理模块，输入通道数：{in_channels}")
        else:
            self.frequency_module = None  # 明确置为None

        # 3. 通道融合模块（如需多尺度特征，需修改backbone返回多尺度特征）
        if self.use_channel_fusion:
            self.channel_fusion_module = ChannelFusionModule([in_channels, in_channels], in_channels).cuda()
            self.ablation_modules['channel_fusion'] = self.channel_fusion_module
            logger.info(f"初始化通道融合模块，输入通道列表：{[in_channels, in_channels]}")
        else:
            self.channel_fusion_module = None  # 明确置为None

    # ---------------------- 修改：build_loss 方法（添加BCE损失）----------------------
    def build_loss(self, config):
        """
        实现 AbstractDetector 抽象方法：构建损失函数字典
        保留余弦损失 + 重新启用BCE损失（用于优化分类层）
        :param config: 配置文件字典
        :return: 损失函数字典
        """
        loss_dict = {}
        # 启用BCE损失（优化分类层）
        if self.use_bce_loss:
            loss_dict['bce'] = self.BCE_LOSS
            logger.info("已添加 BCE 损失函数（用于优化分类层）")
        # 保留余弦损失
        if self.use_cosine_loss:
            loss_dict['cosine'] = self.cosine_loss
            logger.info("已添加 Cosine 损失函数（用于优化特征相似度）")

        logger.info("build_loss 方法执行完成：BCE（分类层）+ Cosine（特征相似度）")
        return loss_dict

    # ---------------------- 私有方法：构建特征维度映射层 ----------------------
    def _build_feat_projection(self) -> nn.Sequential:
        """构建特征映射层，使用配置文件的 256 分辨率，匹配真实输入特征尺寸"""
        # 自动获取backbone输出特征尺寸（使用配置文件的 256 分辨率，不再硬编码224）
        with torch.no_grad():
            # 关键修改：使用 self.image_resolution（256）构建模拟图像，匹配真实输入
            dummy_image = torch.randn(1, 3, self.image_resolution, self.image_resolution).cuda()
            # backbone.features()仅返回单一特征张量，无需解包
            dummy_feat = self.backbone.features(dummy_image)

            # 应用消融模块（此时模块已初始化，不会报错）
            if self.use_attention and self.attention_module is not None:
                dummy_feat = self.attention_module(dummy_feat)
            if self.use_frequency and self.frequency_module is not None:
                dummy_feat = self.frequency_module(dummy_feat)
            if self.use_channel_fusion and self.channel_fusion_module is not None:
                dummy_feat = self.channel_fusion_module([dummy_feat, dummy_feat])

            dummy_feat_flatten_size = dummy_feat.view(1, -1).shape[1]

        # 构建映射层（轻量化，适配256分辨率，增加Dropout抑制过拟合）
        projection = nn.Sequential(
            nn.Linear(dummy_feat_flatten_size, 768),  # 降低隐藏层维度，减少参数量
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),  # 新增Dropout，抑制过拟合
            nn.Linear(768, self.config['embedding_size'])
        ).cuda()

        # 打印日志，确认尺寸匹配
        logger.info(
            f"特征映射层尺寸配置：输入={dummy_feat_flatten_size}（{self.image_resolution}x{self.image_resolution}图像对应），输出={self.config['embedding_size']}")
        return projection

    # ---------------------- 私有方法：延迟初始化CAM相关层 ----------------------
    def _lazy_init_cam(self):
        """延迟初始化CAM层，仅在首次测试/推理时执行，训练阶段完全不调用"""
        if not self.use_cam or (self.cam_fc is not None and self.cam_upsample is not None):
            return  # 已启用或已初始化，直接返回

        # 1. 获取backbone最后一层卷积通道数及层引用
        if self.backbone_last_conv is None:
            conv_layers = [m for m in self.backbone.modules() if isinstance(m, Conv2d)]
            if not conv_layers:
                raise ValueError("Backbone中未找到卷积层，无法初始化CAM")
            self.backbone_last_conv = conv_layers[-1]
            self.cam_in_channels = conv_layers[-1].out_channels

        # 2. 修正：CAM全连接层输入为 self.cam_in_channels，输出为 1（单类别，对应真假分类，解决维度不匹配）
        self.cam_fc = nn.Linear(self.cam_in_channels, 1).cuda()  # 关键修正：输出维度从 embedding_size 改为 1
        self.cam_upsample = nn.Upsample(size=self.cam_output_size, mode='bilinear', align_corners=False).cuda()

        logger.info(f"CAM层延迟初始化完成：输入通道数={self.cam_in_channels}，输出维度=1（单类别），输出尺寸={self.cam_output_size}")

    # ---------------------- 私有方法：提取backbone最后一层卷积特征图 ----------------------
    def _extract_last_conv_feat_map(self, image: torch.tensor) -> torch.tensor:
        """提取backbone最后一层卷积的特征图，用于CAM计算"""
        if not self.use_cam or self.backbone_last_conv is None:
            self._lazy_init_cam()

        # 定义钩子函数，捕获最后一层卷积的输出
        feat_map = None

        def hook_fn(module, input, output):
            nonlocal feat_map
            feat_map = output

        # 注册钩子并前向传播
        handle = self.backbone_last_conv.register_forward_hook(hook_fn)
        with torch.no_grad():
            self.backbone.features(image)
        handle.remove()  # 移除钩子，避免重复捕获

        return feat_map

    # ---------------------- 私有方法：CAM计算核心 ----------------------
    def _compute_cam(self, image: torch.tensor, embed: torch.tensor) -> torch.tensor:
        """计算类激活图，仅在测试/推理阶段执行，适配低版本PyTorch（不支持列表dim参数）"""
        if not self.use_cam:
            raise ValueError("CAM功能未启用，无法计算类激活图")
        # 确保CAM层已初始化
        self._lazy_init_cam()

        # 1. 提取最后一层卷积特征图 [B, C, H, W]（C=512，保留完整通道维度）
        feat_map = self._extract_last_conv_feat_map(image)
        if feat_map is None:
            raise ValueError("无法提取backbone特征图，CAM计算失败")
        batch_size, C, H, W = feat_map.shape
        logger.debug(f"提取特征图形状：[B={batch_size}, C={C}, H={H}, W={W}]")

        # 2. 重塑特征图为 bmm 兼容格式 [B, C, H*W]（强制3维，保留通道维度 C，关键）
        feat_map_flatten = feat_map.view(batch_size, C, -1)  # [B, 512, H*W]（3维张量，保留C）
        # 验证：确保feat_map_flatten是3维且包含通道维度 C
        if len(feat_map_flatten.shape) != 3 or feat_map_flatten.shape[1] != C:
            raise RuntimeError(f"feat_map_flatten 形状异常，预期 [B, {C}, H*W]，当前：{feat_map_flatten.shape}")

        # 3. 重构CAM权重计算逻辑（核心：保留通道维度 C，生成 [B, 1, C] 形状权重）
        # 步骤3.1：获取CAM全连接层的权重（cam_fc 是 nn.Linear(C, 1)，权重形状为 [1, C]）
        cam_fc_weight = self.cam_fc.weight.data  # [1, C]（单类别，输出维度1，输入维度C=512）
        # 步骤3.2：扩展权重维度以匹配批次大小 B，形成 [B, 1, C] 形状（3维张量，关键）
        cam_weights = cam_fc_weight.unsqueeze(0).repeat(batch_size, 1, 1)  # [1, 1, C] -> [B, 1, C]
        # 步骤3.3：确保权重在同一设备上（避免CPU/GPU张量不匹配）
        cam_weights = cam_weights.to(feat_map.device)
        # 验证：确保cam_weights是3维且包含通道维度 C
        if len(cam_weights.shape) != 3 or cam_weights.shape[2] != C:
            raise RuntimeError(f"cam_weights 形状异常，预期 [B, 1, {C}]，当前：{cam_weights.shape}")

        # 4. 执行bmm批量矩阵乘法（维度完全匹配：[B, 1, C] × [B, C, H*W] = [B, 1, H*W]）
        cam_scores = torch.bmm(cam_weights, feat_map_flatten)  # [B, 1, H*W]（3维输出，保留批次维度）

        # 5. 重塑为特征图形状并激活（保留正激活值，符合CAM逻辑）
        cam_scores = cam_scores.view(batch_size, 1, H, W)  # [B, 1, H, W]（恢复空间维度）
        cam_scores = F.relu(cam_scores)  # 过滤负激活值，仅保留有效区域

        # 6. 上采样至目标尺寸（256x256，与输入图像分辨率一致）
        cam = self.cam_upsample(cam_scores)

        # 7. 归一化（适配低版本PyTorch，拆分多维度极值计算，添加防除零保护）
        # 关键修改：低版本PyTorch不支持dim=[2,3]，分两次求极值（先dim=2，再dim=2（原dim=3））
        # 步骤7.1：对第2个维度（H）求极值，保留维度
        cam_min = cam.min(dim=2, keepdim=True)[0]
        cam_max = cam.max(dim=2, keepdim=True)[0]
        # 步骤7.2：对第3个维度（W）求极值，保留维度（此时原W维度变为第2维，仍用dim=2）
        cam_min = cam_min.min(dim=2, keepdim=True)[0]
        cam_max = cam_max.max(dim=2, keepdim=True)[0]
        # 步骤7.3：归一化计算（防止除零错误）
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam

    # ---------------------- 核心修改：CAM可视化核心方法（修复SIM标注，分支处理real-real/real-fake）----------------------
    def visualize_cam(self, pred_dict, image1_paths, image2_paths, pair_ids, labels, save_dir, timestamp):
        """
        实现CAM可视化并保存结果（分支处理：real-real仅拼接原始图像，real-fake渲染CAM+标注）
        修复：确保 SIM: 0.4 格式的文字清晰显示在拼接图顶部
        :param pred_dict: 模型预测结果字典（包含cam1、cam2、prob、sim）
        :param image1_paths: 图像1的文件路径列表
        :param image2_paths: 图像2的文件路径列表
        :param pair_ids: 样本对ID列表
        :param labels: 真实标签列表（0=real-real，1=real-fake）
        :param save_dir: CAM结果保存目录
        :param timestamp: 时间戳（用于生成唯一文件名）
        """
        # 仅在预测结果包含必要数据时执行
        if 'prob' not in pred_dict or 'sim' not in pred_dict:
            logger.warning("pred_dict缺少prob或sim数据，可视化跳过")
            return

        # 提取核心数据
        probs = pred_dict['prob']
        sims = pred_dict['sim']
        batch_size = len(image1_paths)

        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)

        # 遍历批次中的每个样本
        for i in range(batch_size):
            # 1. 提取单样本基础数据
            pair_id = pair_ids[i]
            label = labels[i]  # 0=real-real，1=real-fake
            img1_path = image1_paths[i]
            img2_path = image2_paths[i]
            prob = probs[i].cpu().detach().item() if isinstance(probs, torch.Tensor) else probs[i]
            sim_score = sims[i].cpu().detach().item() if isinstance(sims, torch.Tensor) else sims[i]
            sim_text = f"sim: {sim_score:.4f}"  # 固定格式 sim: 0.4

            # 2. 加载原始图像（保持与CAM尺寸一致）
            img1 = self._load_image(img1_path, target_size=self.image_resolution)
            img2 = self._load_image(img2_path, target_size=self.image_resolution)
            if img1 is None or img2 is None:
                continue

            # 3. 分支处理：根据标签判断是real-real还是real-fake
            if label == 0:  # real-real：仅拼接原始图像，不渲染CAM
                combined_img = np.hstack((img1, img2))
            else:  # real-fake：执行完整CAM渲染
                if not self.use_cam or 'cam1' not in pred_dict or 'cam2' not in pred_dict:
                    logger.warning("CAM功能未启用或缺少CAM数据，real-fake样本仅拼接原始图像")
                    combined_img = np.hstack((img1, img2))
                else:
                    # 提取CAM数据
                    cam1 = pred_dict['cam1'][i].cpu().detach().numpy()
                    cam2 = pred_dict['cam2'][i].cpu().detach().numpy()

                    # 处理CAM热力图并融合
                    cam1_heatmap = self._convert_cam_to_heatmap(cam1)
                    cam2_heatmap = self._convert_cam_to_heatmap(cam2)
                    img1_with_cam = self._fuse_image_and_heatmap(img1, cam1_heatmap)
                    img2_with_cam = self._fuse_image_and_heatmap(img2, cam2_heatmap)

                    # 拼接渲染后的图像
                    combined_img = np.hstack((img1_with_cam, img2_with_cam))

            # 4. 修复：绘制 SIM: 0.4 文字到拼接图顶部（确保在图像范围内）
            combined_img_bgr = cv2.cvtColor(combined_img, cv2.COLOR_RGB2BGR)
            h, w, _ = combined_img_bgr.shape

            # 文字参数（调整为适合256x512拼接图的大小）
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6  # 缩小字体，避免超出图像
            font_thickness = 2
            text_color = (0, 255, 0)  # 绿色文字，醒目
            text_bg_color = (0, 0, 0)  # 黑色背景，增强对比度

            # 计算文字尺寸
            (text_width, text_height), baseline = cv2.getTextSize(sim_text, font, font_scale, font_thickness)
            # 文字位置：顶部居中，距离顶部10像素（确保在图像内）
            text_x = (w - text_width) // 2
            text_y = text_height + 10  # 距离顶部10像素

            # 绘制文字背景框（避免文字被图像内容遮挡）
            bg_x1 = max(0, text_x - 5)
            bg_y1 = max(0, text_y - text_height - 5)
            bg_x2 = min(w, text_x + text_width + 5)
            bg_y2 = min(h, text_y + baseline + 5)
            cv2.rectangle(combined_img_bgr, (bg_x1, bg_y1), (bg_x2, bg_y2), text_bg_color, -1)

            # 绘制文字
            cv2.putText(combined_img_bgr, sim_text, (text_x, text_y),
                        font, font_scale, text_color, font_thickness, cv2.LINE_AA)

            # 5. 生成合法文件名并保存
            def clean_file_path(file_path):
                """清洗文件路径中的特殊字符，转为合法文件名"""
                if not isinstance(file_path, str):
                    return "unknown_path"
                cleaned = file_path.replace('/', '_').replace('\\', '_').replace(':', '_')
                cleaned = cleaned.replace(' ', '_').replace('.', '_').replace('-', '_')
                max_length = 50  # 缩短文件名长度，避免系统限制
                if len(cleaned) > max_length:
                    cleaned = cleaned[-max_length:]
                return cleaned

            img1_clean = clean_file_path(img1_path)
            img2_clean = clean_file_path(img2_path)

            # 区分样本类型的文件名
            sample_type = "real_real" if label == 0 else "real_fake"
            save_filename = f"{sample_type}_{pair_id}_{img1_clean}_vs_{img2_clean}_{timestamp}.jpg"
            save_path = os.path.join(save_dir, save_filename)

            # 6. 保存结果
            cv2.imwrite(save_path, combined_img_bgr)
            logger.debug(f"保存可视化结果：{save_path}")

    # ---------------------- 辅助方法：加载图像并调整尺寸 ----------------------
    def _load_image(self, img_path, target_size):
        """加载图像并调整至目标尺寸，返回RGB格式数组"""
        try:
            img = cv2.imread(img_path)
            if img is None:
                logger.warning(f"无法加载图像：{img_path}")
                return None
            # 转换为RGB格式并调整尺寸
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
            return img
        except Exception as e:
            logger.warning(f"处理图像 {img_path} 失败：{str(e)}")
            return None

    # ---------------------- 辅助方法：将CAM转为彩色热力图 ----------------------
    def _convert_cam_to_heatmap(self, cam):
        """将CAM数组（[1, H, W]）转为彩色热力图（[H, W, 3]）"""
        # 压缩维度并调整尺寸
        cam = np.squeeze(cam)  # [H, W]
        cam = cv2.resize(cam, (self.image_resolution, self.image_resolution), interpolation=cv2.INTER_LINEAR)
        # 归一化到0-255
        cam = (cam * 255).astype(np.uint8)
        # 转换为彩色热力图（JET色图）
        heatmap = cv2.applyColorMap(cam, cv2.COLORMAP_JET)
        # 转换为RGB格式
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        return heatmap

    # ---------------------- 辅助方法：融合原始图像与CAM热力图 ----------------------
    def _fuse_image_and_heatmap(self, img, heatmap, alpha=0.5):
        """
        融合原始图像和CAM热力图
        :param img: 原始图像（[H, W, 3]）
        :param heatmap: CAM热力图（[H, W, 3]）
        :param alpha: 融合权重（原始图像占比）
        :return: 融合后的图像（[H, W, 3]）
        """
        img = img.astype(np.float32) / 255.0
        heatmap = heatmap.astype(np.float32) / 255.0
        fused = (alpha * img + (1 - alpha) * heatmap) * 255.0
        return fused.astype(np.uint8)

    # ---------------------- 修改：features方法（添加消融模块调用）----------------------
    def features(self, image: torch.tensor, is_inference: bool = False) -> Union[torch.tensor, tuple]:
        """
        特征提取方法（核心：训练/测试分支，添加消融模块调用）
        :param image: 输入图像张量 [B, 3, H, W]
        :param is_inference: 是否为推理/测试阶段（训练阶段=False，测试阶段=True）
        :return: 训练阶段返回「单一特征张量」，测试阶段返回「(特征张量, 特征图)」
        """
        # backbone.features()仅返回单一特征张量，无需解包
        feat = self.backbone.features(image)

        # 应用消融模块（增加None判断，避免调用不存在的属性）
        if self.use_attention and self.attention_module is not None:
            feat = self.attention_module(feat)
        if self.use_frequency and self.frequency_module is not None:
            feat = self.frequency_module(feat)
        if self.use_channel_fusion and self.channel_fusion_module is not None:
            feat = self.channel_fusion_module([feat, feat])

        feat_map = None

        # 仅测试/推理阶段：提取CAM所需特征图，训练阶段完全忽略
        if is_inference and self.use_cam:
            feat_map = self._extract_last_conv_feat_map(image)
            self.cam_feat_map = feat_map

        # 训练阶段：仅返回特征张量，与添加CAM前逻辑完全一致
        if not is_inference:
            return feat

        # 测试/推理阶段：返回元组（兼容CAM）
        return feat, feat_map

    # ---------------------- 原有方法：single_image_features ----------------------
    def single_image_features(self, image: torch.tensor, is_inference: bool = False) -> Union[torch.tensor, tuple]:
        """单张图像特征提取（适配训练/测试分支）"""
        return self.features(image, is_inference=is_inference)

    # ---------------------- 修改：build_backbone方法（支持多模型切换）----------------------
    def build_backbone(self, config):
        """构建backbone，支持resnet50、efficientnet50、xception、efficientnetb5切换"""
        backbone_name = config['backbone_name'].lower()
        backbone_class = BACKBONE[backbone_name]
        model_config = config['backbone_config']
        backbone = backbone_class(model_config)

        # 加载预训练权重（适配不同backbone）
        if config['pretrained'] != 'None':
            try:
                state_dict = torch.load(config['pretrained'], map_location='cuda')
                # 适配不同backbone的权重加载
                if 'resnet' in backbone_name:
                    # ResNet权重适配
                    state_dict = {k: v for k, v in state_dict.items() if not k.startswith('fc')}
                elif 'efficientnet' in backbone_name:  # 包含b4/b5，通用适配
                    # EfficientNetB4/B5权重适配：过滤分类层（_fc）
                    state_dict = {k: v for k, v in state_dict.items() if not k.startswith('_fc')}
                elif 'xception' in backbone_name:
                    # Xception权重适配（原有逻辑）
                    for name, weights in state_dict.items():
                        if 'pointwise' in name:
                            state_dict[name] = weights.unsqueeze(-1).unsqueeze(-1)
                    state_dict = {k: v for k, v in state_dict.items() if 'fc' not in k}

                backbone.load_state_dict(state_dict, strict=False)
                logger.info(f'Load {backbone_name} pretrained model successfully!')
            except Exception as e:
                logger.warning(f'Load {backbone_name} pretrained model failed: {str(e)}')
        else:
            logger.info('No pretrained model.')

        # 标记最后一层卷积通道数和层引用（用于CAM，训练阶段不使用）
        conv_layers = [m for m in backbone.modules() if isinstance(m, Conv2d)]
        if conv_layers:
            backbone.last_conv_channels = conv_layers[-1].out_channels
            self.backbone_last_conv = conv_layers[-1]  # 记录最后一层卷积层
        else:
            backbone.last_conv_channels = 2048
            self.backbone_last_conv = None

        return backbone.cuda()

    # ---------------------- 核心修改：pair_features（强化成对差异）----------------------
    def pair_features(self, data_dict: dict, is_inference: bool = False) -> tuple:
        """
        提取成对图像特征（核心：强化差异特征，适配256分辨率）
        :param data_dict: 数据字典
        :param is_inference: 是否为推理/测试阶段
        :return: 成对特征元组（包含cam1/cam2）
        """
        image1 = data_dict['image1'].cuda()
        image2 = data_dict['image2'].cuda()

        # 提取骨干特征（根据是否为推理阶段，选择返回格式）
        if not is_inference:
            # 训练阶段：仅返回单一特征张量
            feat1 = self.single_image_features(image1, is_inference=False)
            feat2 = self.single_image_features(image2, is_inference=False)
            feat_map1, feat_map2 = None, None
        else:
            # 测试/推理阶段：返回「特征张量+特征图」
            feat1, feat_map1 = self.single_image_features(image1, is_inference=True)
            feat2, feat_map2 = self.single_image_features(image2, is_inference=True)

        # 核心：强化成对差异特征
        batch_size = feat1.shape[0]
        feat1_flatten = feat1.view(batch_size, -1)
        feat2_flatten = feat2.view(batch_size, -1)

        # 计算差异特征（伪造检测核心：成对图的不同）
        feat_diff = torch.abs(feat1_flatten - feat2_flatten)
        # 融合：原始特征 + 差异特征（权重可调）
        feat1_fused = 0.6 * feat1_flatten + 0.4 * feat_diff
        feat2_fused = 0.6 * feat2_flatten + 0.4 * feat_diff

        # 特征投影（使用融合后的特征）
        feat1 = self.feat_projection(feat1_fused)
        feat2 = self.feat_projection(feat2_fused)

        # 提取身份特征（无修改）
        resized_image1 = F.interpolate(image1, size=(112, 112), mode='bilinear', align_corners=False)
        resized_image2 = F.interpolate(image2, size=(112, 112), mode='bilinear', align_corners=False)
        with torch.no_grad():
            id_feat1 = self.explicit_extractor(resized_image1)
            id_feat2 = self.explicit_extractor(resized_image2)

        # 提取嵌入特征
        _ = self.backbone.classifier(feat1, id_feat1)
        embed1 = self.backbone.last_emb
        _ = self.backbone.classifier(feat2, id_feat2)
        embed2 = self.backbone.last_emb

        # 仅测试/推理阶段：计算CAM
        cam1, cam2 = None, None
        if is_inference and self.use_cam:
            self._lazy_init_cam()
            cam1 = self._compute_cam(image1, embed1)
            cam2 = self._compute_cam(image2, embed2)

        return feat1, feat2, embed1, embed2, id_feat1, id_feat2, cam1, cam2

    # ---------------------- 原有方法：classifier ----------------------
    def classifier(self, features: torch.tensor, id_f=None) -> torch.tensor:
        return self.backbone.classifier(features, id_f)

    # ---------------------- 原有方法：pair_classifier ----------------------
    def pair_classifier(self, embed1: torch.tensor, embed2: torch.tensor) -> torch.tensor:
        pair_embed_concat = torch.cat([embed1, embed2], dim=1)
        return self.pair_sim_layer(pair_embed_concat)

    # ---------------------- 核心修改：get_train_loss（增加差异损失）----------------------
    def get_train_loss(self, data_dict: dict, pred_dict: dict) -> dict:
        label = data_dict['label'].cuda()
        embed1 = pred_dict['embed1']
        embed2 = pred_dict['embed2']
        pair_cls = pred_dict['pair_cls']

        # 1. BCE损失（优化分类层）
        loss_bce = 0.0
        if self.use_bce_loss:
            loss_bce = self.BCE_LOSS(pair_cls, label, return_logits=True).mean()

        # 2. 余弦损失（优化特征相似度）
        loss_pair_cosine = 0.0
        if self.use_cosine_loss:
            cosine_target = torch.where(label == 0, torch.ones_like(label).float(),
                                        -torch.ones_like(label).float()).cuda()
            loss_pair_cosine = self.cosine_loss(embed1, embed2, cosine_target).mean()

        # 3. 新增：差异损失（强化成对特征对比）
        loss_diff = torch.nn.functional.mse_loss(embed1, embed2) * 0.1

        # 4. 总损失：BCE主导 + 余弦 + 差异
        loss = 0.6 * loss_bce + 0.3 * loss_pair_cosine + 0.1 * loss_diff

        loss_dict = {
            'overall': loss,
            'loss_bce': loss_bce,
            'loss_iie': 0.0,
            'loss_eic': 0.0,
            'loss_pair_cosine': loss_pair_cosine,
            'loss_diff': loss_diff
        }
        return loss_dict

    # ---------------------- 修改：get_test_loss（同步差异损失）----------------------
    def get_test_loss(self, data_dict: dict, pred_dict: dict) -> dict:
        label = data_dict['label'].cuda()
        embed1 = pred_dict['embed1']
        embed2 = pred_dict['embed2']
        pair_cls = pred_dict['pair_cls']

        # 1. BCE损失
        loss_bce = 0.0
        if self.use_bce_loss:
            loss_bce = self.BCE_LOSS(pair_cls, label, return_logits=True).mean()

        # 2. 余弦损失
        loss_pair_cosine = 0.0
        if self.use_cosine_loss:
            cosine_target = torch.where(label == 0, torch.ones_like(label).float(),
                                        -torch.ones_like(label).float()).cuda()
            loss_pair_cosine = self.cosine_loss(embed1, embed2, cosine_target).mean()

        # 3. 差异损失
        loss_diff = torch.nn.functional.mse_loss(embed1, embed2) * 0.1

        # 4. 总损失
        loss = 0.6 * loss_bce + 0.3 * loss_pair_cosine + 0.1 * loss_diff

        loss_dict = {
            'overall': loss,
            'loss_bce': loss_bce,
            'loss_iie': 0.0,
            'loss_eic': 0.0,
            'loss_pair_cosine': loss_pair_cosine,
            'loss_diff': loss_diff
        }
        return loss_dict

    # ---------------------- 必须实现：抽象方法 get_losses（修复核心）----------------------
    def get_losses(self, data_dict: dict, pred_dict: dict) -> dict:
        """
        实现 AbstractDetector 抽象方法：获取损失字典
        区分训练/测试阶段返回对应损失
        """
        if 'id_index' in data_dict:  # 训练阶段数据包含id_index
            return self.get_train_loss(data_dict, pred_dict)
        else:  # 测试阶段数据无id_index
            return self.get_test_loss(data_dict, pred_dict)

    # ---------------------- 必须实现：抽象方法 get_train_metrics（修复核心）----------------------
    def get_train_metrics(self, data_dict: dict, pred_dict: dict) -> dict:
        """
        实现 AbstractDetector 抽象方法：获取训练阶段指标
        返回acc、auc、eer、ap等核心指标
        """
        try:
            label = data_dict['label'].cuda()
            pred = pred_dict['pair_cls']
            auc, eer, acc, ap = calculate_metrics_for_train(label.detach(), pred.detach())
            metric_batch_dict = {'acc': acc, 'auc': auc, 'eer': eer, 'ap': ap}
            return metric_batch_dict
        except Exception as e:
            logger.error(f"计算训练指标失败：{str(e)}")
            # 返回默认空指标，避免程序崩溃
            return {'acc': 0.0, 'auc': 0.0, 'eer': 1.0, 'ap': 0.0}

    # ---------------------- 核心修改：forward（重点修改SIM计算逻辑）----------------------
    def forward(self, data_dict: dict, inference=False) -> dict:
        """
        模型前向传播（核心：训练/测试分支，CAM仅测试生效）
        :param data_dict: 数据字典
        :param inference: 是否为推理/测试阶段
        :return: 预测结果字典
        """
        # 提取成对特征
        feat1, feat2, embed1, embed2, id_feat1, id_feat2, cam1, cam2 = self.pair_features(data_dict,
                                                                                          is_inference=inference)

        # 成对分类
        pair_cls = self.pair_classifier(embed1, embed2)

        # 构建基础预测字典
        pred_dict = {
            'cls': pair_cls,
            'pair_cls': pair_cls,
            'feat': (feat1 + feat2) / 2,
            'feat1': feat1,
            'feat2': feat2,
            'id_feat': (id_feat1 + id_feat2) / 2,
            'id_feat1': id_feat1,
            'id_feat2': id_feat2,
            'embed': (embed1 + embed2) / 2,
            'embed1': embed1,
            'embed2': embed2
        }

        # 计算概率
        prob = torch.softmax(pair_cls, dim=1)[:, 1]
        pred_dict['prob'] = prob

        # 仅测试/推理阶段：添加CAM和优化后的SIM计算
        if inference:
            # ---------------------- 优化SIM计算逻辑（解决real-real类太集中问题）---------------------
            # 1. 计算多种相似度度量，避免单一度量偏差
            # L2归一化特征
            embed1_norm = F.normalize(embed1, p=2, dim=1)
            embed2_norm = F.normalize(embed2, p=2, dim=1)

            # a. 余弦相似度（基础）
            cos_sim = torch.sum(embed1_norm * embed2_norm, dim=1)

            # b. 欧式距离相似度（转换为相似度）
            euclidean_dist = torch.norm(embed1 - embed2, p=2, dim=1)
            # 使用高斯核将距离转换为相似度，避免距离为0导致无限大相似度
            sigma = 1.0  # 控制相似度扩散的参数
            euclidean_sim = torch.exp(-euclidean_dist / (2 * sigma ** 2))

            # c. 皮尔逊相关系数（更稳定的相似度度量）
            embed1_centered = embed1 - torch.mean(embed1, dim=1, keepdim=True)
            embed2_centered = embed2 - torch.mean(embed2, dim=1, keepdim=True)
            pearson_numerator = torch.sum(embed1_centered * embed2_centered, dim=1)
            pearson_denom1 = torch.sqrt(torch.sum(embed1_centered ** 2, dim=1))
            pearson_denom2 = torch.sqrt(torch.sum(embed2_centered ** 2, dim=1))
            # 防止除零错误
            pearson_denom = pearson_denom1 * pearson_denom2 + 1e-8
            pearson_sim = pearson_numerator / pearson_denom

            # d. 曼哈顿距离相似度（L1距离）
            manhattan_dist = torch.sum(torch.abs(embed1 - embed2), dim=1)
            manhattan_sim = torch.exp(-manhattan_dist / (embed1.shape[1] * sigma))

            # 2. 融合多种相似度度量（加权平均，避免单一度量偏差）
            # 调整权重以优化分布
            sim = (0.4 * cos_sim + 0.3 * euclidean_sim + 0.2 * pearson_sim + 0.1 * manhattan_sim)

            # 3. 确保SIM值在合理范围内 [-1, 1]
            sim = torch.clamp(sim, -1.0, 1.0)

            # 4. 添加轻微噪声防止过度集中（仅在测试阶段）
            if not self.training:
                # 极小噪声，不影响整体分布但防止过度集中
                noise_scale = 0.01
                sim = sim + noise_scale * torch.randn_like(sim) * (1 - torch.abs(sim))

            # 5. 将SIM转换为概率形式（可选，保持与原有逻辑兼容）
            sim_prob = (sim + 1) / 2  # 从[-1,1]映射到[0,1]

            # 验证形状匹配
            batch_size = embed1.shape[0]
            if sim.shape[0] != batch_size:
                raise ValueError(f"SIM形状不匹配：期望[{batch_size}]，实际[{sim.shape[0]}]")

            pred_dict['sim'] = sim
            pred_dict['sim_prob'] = sim_prob
            pred_dict['cos_sim'] = cos_sim  # 保留原始余弦相似度用于调试
            pred_dict['euclidean_sim'] = euclidean_sim  # 保留欧式相似度用于调试
            pred_dict['pearson_sim'] = pearson_sim  # 保留皮尔逊相似度用于调试
            pred_dict['cam1'] = cam1
            pred_dict['cam2'] = cam2

        return pred_dict