import os
import sys

current_file_path = os.path.abspath(__file__)
parent_dir = os.path.dirname(os.path.dirname(current_file_path))
project_root_dir = os.path.dirname(parent_dir)
sys.path.append(parent_dir)
sys.path.append(project_root_dir)

import pickle
import datetime
import logging
import numpy as np
from copy import deepcopy
from collections import defaultdict
from tqdm import tqdm
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn import DataParallel
from torch.utils.tensorboard import SummaryWriter
from metrics.base_metrics_class import Recorder
from torch.optim.swa_utils import AveragedModel, SWALR
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from sklearn import metrics
from metrics.utils import get_test_metrics

FFpp_pool = ['FaceForensics++', 'FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT']
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Trainer(object):
    def __init__(
            self,
            config,
            model,
            optimizer,
            scheduler,
            logger,
            metric_scoring='auc',
            time_now=datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S'),
            swa_model=None
    ):
        # check if all the necessary components are implemented
        if config is None or model is None or optimizer is None or logger is None:
            raise ValueError("config, model, optimizier, logger, and tensorboard writer must be implemented")

        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.swa_model = swa_model
        self.writers = {}  # dict to maintain different tensorboard writers for each dataset and metric
        self.logger = logger
        self.metric_scoring = metric_scoring
        # maintain the best metric of all epochs
        self.best_metrics_all_time = defaultdict(
            lambda: defaultdict(lambda: float('-inf')
            if self.metric_scoring != 'eer' else float('inf'))
        )
        self.speed_up()  # move model to GPU

        # get current time
        self.timenow = time_now
        # create directory path
        if 'task_target' not in config:
            self.log_dir = os.path.join(
                self.config['log_dir'],
                self.config['model_name'] + '_' + self.timenow
            )
        else:
            task_str = f"_{config['task_target']}" if config['task_target'] is not None else ""
            self.log_dir = os.path.join(
                self.config['log_dir'],
                self.config['model_name'] + task_str + '_' + self.timenow
            )
        os.makedirs(self.log_dir, exist_ok=True)

        # --------------- 核心修改1：从config读取验证集配置，替代硬编码 ---------------
        # 1. 优先读取val_dataset，无则用test_dataset，最后兜底为MegaFaceIDI
        self.val_dataset_names = self.config.get('val_dataset', self.config.get('test_dataset', ['MegaFaceIDI']))
        # 2. 确定核心监控的验证集（取第一个）
        self.monitor_dataset = self.val_dataset_names[0] if self.val_dataset_names else 'MegaFaceIDI'
        self.logger.info(f"自动读取验证集配置：{self.val_dataset_names}，核心监控数据集：{self.monitor_dataset}")

        # --------------- 新增：早停机制初始化 ---------------
        self.early_stopping_config = self.config.get('early_stopping', {})
        self.early_stopping_enable = self.early_stopping_config.get('enable', False)
        if self.early_stopping_enable:
            # 加载早停配置参数
            self.early_stop_monitor = self.early_stopping_config.get('monitor_metric', self.metric_scoring)
            self.early_stop_patience = self.early_stopping_config.get('patience', 3)
            self.early_stop_min_delta = self.early_stopping_config.get('min_delta', 0.0001)
            self.early_stop_restore_best = self.early_stopping_config.get('restore_best_weights', True)

            # 初始化早停状态变量
            self.early_stop_counter = 0  # 无提升轮数计数器
            self.early_stop_best_value = float('-inf') if self.early_stop_monitor != 'eer' else float('inf')
            self.early_stop_best_model_weights = None  # 保存最佳模型权重
            self.early_stop_triggered = False  # 早停触发标记

            logger.info(
                f"早停机制已启用：监控数据集={self.monitor_dataset}, 监控指标={self.early_stop_monitor}, 耐心值={self.early_stop_patience}, 最小提升={self.early_stop_min_delta}")
        else:
            logger.info("早停机制未启用，将训练至指定epoch结束")

    def get_writer(self, phase, dataset_key, metric_key):
        writer_key = f"{phase}-{dataset_key}-{metric_key}"
        if writer_key not in self.writers:
            # update directory path
            writer_path = os.path.join(
                self.log_dir,
                phase,
                dataset_key,
                metric_key,
                "metric_board"
            )
            os.makedirs(writer_path, exist_ok=True)
            # update writers dictionary
            self.writers[writer_key] = SummaryWriter(writer_path)
        return self.writers[writer_key]

    def speed_up(self):
        self.model.to(device)
        self.model.device = device
        if self.config['ddp'] == True:
            num_gpus = torch.cuda.device_count()
            print(f'avai gpus: {num_gpus}')
            # local_rank=[i for i in range(0,num_gpus)]
            self.model = DDP(self.model, device_ids=[self.config['local_rank']], find_unused_parameters=True,
                             output_device=self.config['local_rank'])
            # self.optimizer =  nn.DataParallel(self.optimizer, device_ids=[int(os.environ['LOCAL_RANK'])])

    def setTrain(self):
        self.model.train()
        self.train = True

    def setEval(self):
        self.model.eval()
        self.train = False

    def load_ckpt(self, model_path):
        if os.path.isfile(model_path):
            saved = torch.load(model_path, map_location='cpu')
            suffix = model_path.split('.')[-1]
            if suffix == 'p':
                self.model.load_state_dict(saved.state_dict())
            else:
                self.model.load_state_dict(saved)
            self.logger.info('Model found in {}'.format(model_path))
        else:
            raise NotImplementedError(
                "=> no model found at '{}'".format(model_path))

    def save_ckpt(self, phase, dataset_key, ckpt_info=None):
        save_dir = os.path.join(self.log_dir, phase, dataset_key)
        os.makedirs(save_dir, exist_ok=True)
        ckpt_name = f"ckpt_best.pth"
        save_path = os.path.join(save_dir, ckpt_name)
        if self.config['ddp'] == True:
            torch.save(self.model.state_dict(), save_path)
        else:
            if 'svdd' in self.config['model_name']:
                torch.save({'R': self.model.R,
                            'c': self.model.c,
                            'state_dict': self.model.state_dict(), }, save_path)
            else:
                torch.save(self.model.state_dict(), save_path)
        self.logger.info(f"Checkpoint saved to {save_path}, current ckpt is {ckpt_info}")

    def save_swa_ckpt(self):
        save_dir = self.log_dir
        os.makedirs(save_dir, exist_ok=True)
        ckpt_name = f"swa.pth"
        save_path = os.path.join(save_dir, ckpt_name)
        torch.save(self.swa_model.state_dict(), save_path)
        self.logger.info(f"SWA Checkpoint saved to {save_path}")

    def save_feat(self, phase, fea, dataset_key):
        save_dir = os.path.join(self.log_dir, phase, dataset_key)
        os.makedirs(save_dir, exist_ok=True)
        features = fea
        feat_name = f"feat_best.npy"
        save_path = os.path.join(save_dir, feat_name)
        np.save(save_path, features)
        self.logger.info(f"Feature saved to {save_path}")

    def save_data_dict(self, phase, data_dict, dataset_key):
        save_dir = os.path.join(self.log_dir, phase, dataset_key)
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, f'data_dict_{phase}.pickle')
        with open(file_path, 'wb') as file:
            pickle.dump(data_dict, file)
        self.logger.info(f"data_dict saved to {file_path}")

    def save_metrics(self, phase, metric_one_dataset, dataset_key):
        save_dir = os.path.join(self.log_dir, phase, dataset_key)
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, 'metric_dict_best.pickle')
        with open(file_path, 'wb') as file:
            pickle.dump(metric_one_dataset, file)
        self.logger.info(f"Metrics saved to {file_path}")

    # --------------- 核心修改2：早停方法使用动态读取的验证集名称 ---------------
    def update_early_stopping(self, current_metric_value, dataset_key=None):
        """
        更新早停状态，判断是否触发早停
        :param current_metric_value: 当前轮次的监控指标值
        :param dataset_key: 监控的数据集名称（默认使用config配置的验证集）
        """
        if not self.early_stopping_enable or self.early_stop_triggered:
            return

        # 使用传入的数据集名称，无则使用config配置的验证集
        monitor_dataset = dataset_key or self.monitor_dataset

        # 标准化指标判断（AUC/ACC越大越好，EER越小越好）
        is_better = False
        if self.early_stop_monitor != 'eer':
            # 越大越好的指标（AUC/ACC/AP）
            improvement = current_metric_value - self.early_stop_best_value
            if improvement >= self.early_stop_min_delta:
                is_better = True
        else:
            # 越小越好的指标（EER）
            improvement = self.early_stop_best_value - current_metric_value
            if improvement >= self.early_stop_min_delta:
                is_better = True

        if is_better:
            # 指标有有效提升：重置计数器，更新最佳值，保存最佳权重
            self.early_stop_counter = 0
            self.early_stop_best_value = current_metric_value
            self.logger.info(
                f"早停监控[{monitor_dataset}]：指标{self.early_stop_monitor}提升{improvement:.6f}，更新最佳值为{self.early_stop_best_value:.6f}")

            # 保存最佳模型权重（区分DDP和普通模型）
            if self.config['ddp']:
                self.early_stop_best_model_weights = deepcopy(self.model.module.state_dict())
            else:
                self.early_stop_best_model_weights = deepcopy(self.model.state_dict())
        else:
            # 指标无有效提升：增加计数器
            self.early_stop_counter += 1
            self.logger.info(
                f"早停监控[{monitor_dataset}]：指标无有效提升，当前无提升轮数={self.early_stop_counter}/{self.early_stop_patience}")

            # 判断是否触发早停
            if self.early_stop_counter >= self.early_stop_patience:
                self.early_stop_triggered = True
                self.logger.info(f"早停触发[{monitor_dataset}]：连续{self.early_stop_patience}轮指标无提升，停止训练")

                # 恢复最佳模型权重（如果配置开启）
                if self.early_stop_restore_best and self.early_stop_best_model_weights is not None:
                    if self.config['ddp']:
                        self.model.module.load_state_dict(self.early_stop_best_model_weights)
                    else:
                        self.model.load_state_dict(self.early_stop_best_model_weights)
                    self.logger.info(
                        f"早停[{monitor_dataset}]：已恢复最佳模型权重（{self.early_stop_monitor}={self.early_stop_best_value:.6f}）")

    def train_step(self, data_dict):
        if self.config['optimizer']['type'] == 'sam':
            for i in range(2):
                predictions = self.model(data_dict)
                losses = self.model.get_losses(data_dict, predictions)
                if i == 0:
                    pred_first = predictions
                    losses_first = losses
                self.optimizer.zero_grad()
                losses['overall'].backward()
                if i == 0:
                    self.optimizer.first_step(zero_grad=True)
                else:
                    self.optimizer.second_step(zero_grad=True)
            return losses_first, pred_first
        else:
            predictions = self.model(data_dict)
            if type(self.model) is DDP:
                losses = self.model.module.get_losses(data_dict, predictions)
            else:
                losses = self.model.get_losses(data_dict, predictions)
            self.optimizer.zero_grad()
            losses['overall'].backward()
            self.optimizer.step()

            return losses, predictions

    def train_epoch(
            self,
            epoch,
            train_data_loader,
            val_data_loaders=None,  # 核心修改3：新增val_data_loaders参数（优先用验证集）
            test_data_loaders=None,  # 保留test_data_loaders，兼容原有调用
    ):

        self.logger.info("===> Epoch[{}] start!".format(epoch))
        if epoch >= 1:
            times_per_epoch = 2
        else:
            times_per_epoch = 1

        # times_per_epoch=4

        # 核心修改4：优先用验证集的loader，无则用测试集（兼容原有逻辑）
        eval_data_loaders = val_data_loaders if val_data_loaders is not None else test_data_loaders
        test_step = len(train_data_loader) // times_per_epoch  # test 10 times per epoch
        step_cnt = epoch * len(train_data_loader)

        # save the training data_dict
        data_dict = train_data_loader.dataset.data_dict
        self.save_data_dict('train', data_dict, ','.join(self.config['train_dataset']))
        # define training recorder
        train_recorder_loss = defaultdict(Recorder)
        train_recorder_metric = defaultdict(Recorder)

        for iteration, data_dict in tqdm(enumerate(train_data_loader), total=len(train_data_loader)):
            # 若早停已触发，直接终止本轮epoch和后续训练
            if self.early_stop_triggered:
                break

            self.setTrain()
            # 【核心修复1】：仅对PyTorch张量执行设备迁移，跳过list/str等非张量数据
            for key in data_dict.keys():
                # 1. 跳过None值
                if data_dict[key] is None:
                    continue
                # 2. 跳过指定非张量字段（name）
                if key == 'name':
                    continue
                # 3. 仅对torch.Tensor执行cuda()迁移
                if isinstance(data_dict[key], torch.Tensor):
                    data_dict[key] = data_dict[key].to(device)  # 用to(device)替代cuda()，兼容性更强
                # 4. 非张量数据（list/str等）直接跳过，不做处理

            losses, predictions = self.train_step(data_dict)

            # update learning rate

            if 'SWA' in self.config and self.config['SWA'] and epoch > self.config['swa_start']:
                self.swa_model.update_parameters(self.model)

            # compute training metric for each batch data
            if type(self.model) is DDP:
                batch_metrics = self.model.module.get_train_metrics(data_dict, predictions)
            else:
                batch_metrics = self.model.get_train_metrics(data_dict, predictions)

            # store data by recorder
            ## store metric
            for name, value in batch_metrics.items():
                train_recorder_metric[name].update(value)
            ## store loss
            for name, value in losses.items():
                train_recorder_loss[name].update(value)

            # run tensorboard to visualize the training process
            if iteration % 300 == 0 and self.config['local_rank'] == 0:
                if self.config['SWA'] and (epoch > self.config['swa_start'] or self.config['dry_run']):
                    self.scheduler.step()
                # info for loss
                loss_str = f"Iter: {step_cnt}    "
                for k, v in train_recorder_loss.items():
                    v_avg = v.average()
                    if v_avg == None:
                        loss_str += f"training-loss, {k}: not calculated"
                        continue
                    # 转换为标量用于TensorBoard
                    scalar_v_avg = self._convert_to_scalar(v_avg)
                    loss_str += f"training-loss, {k}: {scalar_v_avg}    "
                    # tensorboard-1. loss
                    writer = self.get_writer('train', ','.join(self.config['train_dataset']), k)
                    writer.add_scalar(f'train_loss/{k}', scalar_v_avg, global_step=step_cnt)
                self.logger.info(loss_str)
                # info for metric
                metric_str = f"Iter: {step_cnt}    "
                for k, v in train_recorder_metric.items():
                    v_avg = v.average()
                    if v_avg == None:
                        metric_str += f"training-metric, {k}: not calculated    "
                        continue
                    # 转换为标量用于TensorBoard
                    scalar_v_avg = self._convert_to_scalar(v_avg)
                    metric_str += f"training-metric, {k}: {scalar_v_avg}    "
                    # tensorboard-2. metric
                    writer = self.get_writer('train', ','.join(self.config['train_dataset']), k)
                    writer.add_scalar(f'train_metric/{k}', scalar_v_avg, global_step=step_cnt)
                self.logger.info(metric_str)

                # clear recorder.
                # Note we only consider the current 300 samples for computing batch-level loss/metric
                for name, recorder in train_recorder_loss.items():  # clear loss recorder
                    recorder.clear()
                for name, recorder in train_recorder_metric.items():  # clear metric recorder
                    recorder.clear()

            # run eval (核心修改5：优先用验证集，日志区分val/test)
            if (step_cnt + 1) % test_step == 0:
                if eval_data_loaders is not None and (not self.config['ddp']):
                    eval_phase = 'val' if val_data_loaders is not None else 'test'
                    self.logger.info(f"===> {eval_phase.capitalize()} start!")
                    eval_best_metric = self.eval_epoch(  # 核心修改6：新增eval_epoch方法，统一处理val/test
                        epoch,
                        iteration,
                        eval_data_loaders,
                        step_cnt,
                        phase=eval_phase
                    )
                elif eval_data_loaders is not None and (self.config['ddp'] and dist.get_rank() == 0):
                    eval_phase = 'val' if val_data_loaders is not None else 'test'
                    self.logger.info(f"===> {eval_phase.capitalize()} start!")
                    eval_best_metric = self.eval_epoch(
                        epoch,
                        iteration,
                        eval_data_loaders,
                        step_cnt,
                        phase=eval_phase
                    )
                else:
                    eval_best_metric = None

            step_cnt += 1

        # 本轮epoch结束后，更新早停状态（使用动态获取的验证集核心指标）
        if self.early_stopping_enable and not self.early_stop_triggered:
            # 使用config配置的验证集名称，而非硬编码MegaFaceIDI
            if self.monitor_dataset in self.best_metrics_all_time:
                current_metric = self.best_metrics_all_time[self.monitor_dataset].get(self.early_stop_monitor, 0.0)
                self.update_early_stopping(current_metric, self.monitor_dataset)

        # 兼容原有返回逻辑
        return eval_best_metric if 'eval_best_metric' in locals() else None

    # --------------- 核心修改7：新增eval_epoch方法，统一处理val/test ---------------
    def eval_epoch(self, epoch, iteration, eval_data_loaders, step, phase='val'):
        """
        统一的评估方法，支持val/test阶段
        :param epoch: 轮次
        :param iteration: 迭代数
        :param eval_data_loaders: 评估数据集加载器
        :param step: 全局步数
        :param phase: 阶段（val/test）
        :return: 最佳指标
        """
        # set model to eval mode
        self.setEval()

        # define eval recorder
        losses_all_datasets = {}
        metrics_all_datasets = {}
        best_metrics_per_dataset = defaultdict(dict)
        avg_metric = {'acc': 0, 'auc': 0, 'eer': 0, 'ap': 0, 'video_auc': 0, 'dataset_dict': {}}
        # eval for all data
        keys = eval_data_loaders.keys()
        for key in keys:
            # 若早停已触发，直接终止评估
            if self.early_stop_triggered:
                break

            # save the eval data_dict
            data_dict = eval_data_loaders[key].dataset.data_dict
            self.save_data_dict(phase, data_dict, key)

            # compute loss for each dataset
            losses_one_dataset_recorder, predictions_nps, label_nps, feature_nps = self.test_one_dataset(
                eval_data_loaders[key])

            # 拼接 image1 和 image2 文件名，显示两张图的名字（保留溯源需求）
            if 'image' in data_dict:
                img_names = data_dict['image']
            elif 'image1' in data_dict and 'image2' in data_dict:
                # 拼接两张图的文件名，用下划线分隔，提取纯文件名更整洁
                img_names = [
                    f"{os.path.basename(img1_path)}_{os.path.basename(img2_path)}"
                    for img1_path, img2_path in zip(data_dict['image1'], data_dict['image2'])
                ]
            else:
                # 兜底：生成默认图片名称，避免 KeyError
                img_names = [f"sample_{i}" for i in range(len(predictions_nps))]

            # 修复 get_test_metrics 参数错误，移除不支持的关键字参数
            metric_one_dataset = get_test_metrics(predictions_nps, label_nps, img_names=img_names)

            for metric_name, value in metric_one_dataset.items():
                if metric_name in avg_metric:
                    # 转换为标量后累加，避免数组累加错误
                    scalar_val = self._convert_to_scalar(value)
                    avg_metric[metric_name] += scalar_val
            avg_metric['dataset_dict'][key] = metric_one_dataset[self.metric_scoring]

            if type(self.model) is AveragedModel:
                metric_str = f"Iter Final for SWA:    "
                for k, v in metric_one_dataset.items():
                    scalar_v = self._convert_to_scalar(v)
                    metric_str += f"{phase}-metric, {k}: {scalar_v}    "
                self.logger.info(metric_str)
                continue

            # 核心修改8：调用save_best时传入phase（val/test）
            self.save_best(epoch, iteration, step, losses_one_dataset_recorder, key, metric_one_dataset, phase=phase)

        if len(keys) > 0 and self.config.get('save_avg', False):
            # calculate avg value
            for key in avg_metric:
                if key != 'dataset_dict':
                    avg_metric[key] /= len(keys)
            self.save_best(epoch, iteration, step, None, 'avg', avg_metric, phase=phase)

        self.logger.info(f'===> {phase.capitalize()} Done!')

        # 返回核心监控数据集的指标
        if self.monitor_dataset in self.best_metrics_all_time:
            return {
                self.monitor_dataset: self.best_metrics_all_time[self.monitor_dataset],
                'avg': self.best_metrics_all_time.get('avg', {})
            }

        # 兜底：返回原有完整字典
        return self.best_metrics_all_time

    # --------------- 兼容原有test_epoch方法 ---------------
    def test_epoch(self, epoch, iteration, test_data_loaders, step):
        # 调用统一的eval_epoch方法，指定phase=test
        return self.eval_epoch(epoch, iteration, test_data_loaders, step, phase='test')

    def get_respect_acc(self, prob, label):
        pred = np.where(prob > 0.5, 1, 0)
        judge = (pred == label)
        real_idx = np.where(label == 0)[0]
        fake_idx = np.where(label == 1)[0]
        acc_real = np.count_nonzero(judge[real_idx]) / len(real_idx) if len(real_idx) > 0 else 0.0
        acc_fake = np.count_nonzero(judge[fake_idx]) / len(fake_idx) if len(fake_idx) > 0 else 0.0

        return acc_real, acc_fake

    def test_one_dataset(self, data_loader):
        # define test recorder
        test_recorder_loss = defaultdict(Recorder)
        prediction_lists = []
        feature_lists = []
        label_lists = []
        for i, data_dict in tqdm(enumerate(data_loader), total=len(data_loader)):
            # 若早停已触发，直接终止测试
            if self.early_stop_triggered:
                break

            # get data
            if 'label_spe' in data_dict:
                data_dict.pop('label_spe')  # remove the specific label
            data_dict['label'] = torch.where(data_dict['label'] != 0, 1, 0)  # fix the label to 0 and 1 only

            # 【核心修复2】：测试阶段同样仅对PyTorch张量执行设备迁移
            for key in data_dict.keys():
                # 1. 跳过None值
                if data_dict[key] is None:
                    continue
                # 2. 仅对torch.Tensor执行设备迁移
                if isinstance(data_dict[key], torch.Tensor):
                    data_dict[key] = data_dict[key].to(device)  # 用to(device)替代cuda()，兼容性更强
                # 3. 非张量数据（list/str等）直接跳过，不做处理

            # model forward without considering gradient computation
            predictions = self.inference(data_dict)
            label_lists += list(data_dict['label'].cpu().detach().numpy())
            prediction_lists += list(predictions['prob'].cpu().detach().numpy())
            feature_lists += list(predictions['feat'].cpu().detach().numpy())
            if type(self.model) is not AveragedModel:
                # compute all losses for each batch data
                if type(self.model) is DDP:
                    losses = self.model.module.get_losses(data_dict, predictions)
                else:
                    losses = self.model.get_losses(data_dict, predictions)

                # store data by recorder
                for name, value in losses.items():
                    test_recorder_loss[name].update(value)

        return test_recorder_loss, np.array(prediction_lists), np.array(label_lists), np.array(feature_lists)

    def _convert_to_scalar(self, value):
        """
        辅助函数：从根本上解决数组转标量的各类错误，兼容任意维度数组/张量/其他类型
        核心逻辑：
        1. 多维数组/张量：先求均值（符合指标统计的合理逻辑，而非强行取第一个元素）
        2. 单元素数组/张量：直接提取标量
        3. 空数据/不可转换数据：兜底返回0.0
        """
        if value is None:
            return 0.0

        # 处理 numpy 数组（从根本解决多维数组转标量问题）
        if isinstance(value, np.ndarray):
            # 情况1：空数组，直接返回0.0
            if value.size == 0:
                return 0.0
            # 情况2：多维数组（任意维度>1），先求均值转为标量（合理的统计逻辑，避免取单个元素的片面性）
            if value.ndim > 1:
                return float(np.mean(value))
            # 情况3：一维数组
            if value.ndim == 1:
                # 单元素一维数组，直接提取
                if len(value) == 1:
                    return float(value[0])
                # 多元素一维数组，求均值转为标量
                else:
                    return float(np.mean(value))
            # 情况4：0维数组（已为标量形式），直接转换
            return float(value)

        # 处理 torch 张量（同numpy数组逻辑，保持一致性）
        if isinstance(value, torch.Tensor):
            # 先转移到cpu并脱离计算图，避免梯度相关问题
            tensor_cpu = value.detach().cpu()
            # 情况1：空张量，直接返回0.0
            if tensor_cpu.numel() == 0:
                return 0.0
            # 情况2：多维张量，求均值转为标量
            if len(tensor_cpu.shape) > 1:
                return float(tensor_cpu.mean().item())
            # 情况3：一维张量
            if len(tensor_cpu.shape) == 1:
                # 单元素一维张量，直接提取
                if tensor_cpu.shape[0] == 1:
                    return float(tensor_cpu[0].item())
                # 多元素一维张量，求均值转为标量
                else:
                    return float(tensor_cpu.mean().item())
            # 情况4：0维张量，直接转换
            return float(tensor_cpu.item())

        # 处理原生数值类型（int/float/bool等）
        try:
            return float(value)
        except (TypeError, ValueError):
            # 兜底：无法转换的类型（如字符串、字典等），返回0.0
            return 0.0

    # --------------- 核心修改9：save_best方法新增phase参数，支持val/test ---------------
    def save_best(self, epoch, iteration, step, losses_one_dataset_recorder, key, metric_one_dataset, phase='test'):
        best_metric = self.best_metrics_all_time[key].get(self.metric_scoring,
                                                          float('-inf') if self.metric_scoring != 'eer' else float(
                                                              'inf'))
        # Check if the current score is an improvement
        improved = (metric_one_dataset[self.metric_scoring] > best_metric) if self.metric_scoring != 'eer' else (
                metric_one_dataset[self.metric_scoring] < best_metric)
        if improved:
            # Update the best metric
            self.best_metrics_all_time[key][self.metric_scoring] = metric_one_dataset[self.metric_scoring]
            if key == 'avg':
                self.best_metrics_all_time[key]['dataset_dict'] = metric_one_dataset['dataset_dict']
            # Save checkpoint, feature, and metrics if specified in config
            if self.config['save_ckpt'] and key not in FFpp_pool:
                self.save_ckpt(phase, key, f"{epoch}+{iteration}")  # 保存时区分val/test
            self.save_metrics(phase, metric_one_dataset, key)  # 保存指标时区分val/test
        if losses_one_dataset_recorder is not None:
            # info for each dataset
            loss_str = f"dataset: {key}    step: {step}    "
            for k, v in losses_one_dataset_recorder.items():
                writer = self.get_writer(phase, key, k)  # TensorBoard区分val/test
                v_avg = v.average()
                # 转换为 0 维标量，避免断言错误
                scalar_v = self._convert_to_scalar(v_avg)
                if v_avg == None:
                    loss_str += f"{phase}-loss, {k}: not calculated    "
                    continue
                # tensorboard-1. loss（传入转换后的标量）
                writer.add_scalar(f'{phase}_losses/{k}', scalar_v, global_step=step)
                loss_str += f"{phase}-loss, {k}: {scalar_v}    "
            self.logger.info(loss_str)
        # tqdm.write(loss_str)
        metric_str = f"dataset: {key}    step: {step}    "
        for k, v in metric_one_dataset.items():
            if k == 'pred' or k == 'label' or k == 'dataset_dict':
                continue
            # 核心修复：将 metric 值转换为 0 维标量
            scalar_v = self._convert_to_scalar(v)
            metric_str += f"{phase}-metric, {k}: {scalar_v}    "
            # tensorboard-2. metric（传入转换后的标量，避免 AssertionError）
            writer = self.get_writer(phase, key, k)  # TensorBoard区分val/test
            writer.add_scalar(f'{phase}_metrics/{k}', scalar_v, global_step=step)
        if 'pred' in metric_one_dataset:
            acc_real, acc_fake = self.get_respect_acc(metric_one_dataset['pred'], metric_one_dataset['label'])
            # 转换 acc_real/acc_fake 为标量
            scalar_acc_real = self._convert_to_scalar(acc_real)
            scalar_acc_fake = self._convert_to_scalar(acc_fake)
            metric_str += f'{phase}-metric, acc_real:{scalar_acc_real}; acc_fake:{scalar_acc_fake}'

            # 【新增：将acc_real/acc_fake存入metric_one_dataset，确保被持久化到best_metrics_all_time】
            metric_one_dataset['acc_real'] = scalar_acc_real
            metric_one_dataset['acc_fake'] = scalar_acc_fake

            # 同步写入tensorboard
            writer = self.get_writer(phase, key, 'acc_real')
            writer.add_scalar(f'{phase}_metrics/acc_real', scalar_acc_real, global_step=step)
            writer = self.get_writer(phase, key, 'acc_fake')
            writer.add_scalar(f'{phase}_metrics/acc_fake', scalar_acc_fake, global_step=step)
        self.logger.info(metric_str)

    @torch.no_grad()
    def inference(self, data_dict):
        predictions = self.model(data_dict, inference=True)
        return predictions