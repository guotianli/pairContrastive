from sklearn import metrics
import numpy as np

# 修复1：补全dataset_name参数，支持指定打印具体数据集（如MegaFaceIDI）的详细指标
def parse_metric_for_print(metric_dict, dataset_name=None):
    if metric_dict is None:
        return "无有效指标数据！"

    # 初始化返回字符串
    res_str = "\n"
    res_str += "================================ Each dataset best metric ================================ \n"

    # 优先处理指定数据集（如MegaFaceIDI），打印详细指标
    if dataset_name and dataset_name in metric_dict and dataset_name != 'avg':
        dataset_metrics = metric_dict[dataset_name]
        res_str += f"| 目标数据集：{dataset_name} | \n"
        for k, v in dataset_metrics.items():
            # 跳过无需打印的大数组/字典
            if k not in ['pred', 'label', 'dataset_dict']:
                # 格式化数值，避免科学计数法，保留4位小数
                try:
                    val = float(v)
                    res_str += f"|   {k} = {val:.4f} | \n"
                except (TypeError, ValueError):
                    res_str += f"|   {k} = {v} | \n"
        res_str += "============================================================================================= \n"
        return res_str

    # 原有逻辑：遍历所有数据集（兼容avg）
    for key, value in metric_dict.items():
        if key != 'avg':
            res_str += f"| {key}: "
            for k, v in value.items():
                # 只打印标量指标，跳过数组/字典
                if k not in ['pred', 'label', 'dataset_dict'] and isinstance(v, (int, float, np.number)):
                    res_str += f" {k}={float(v):.4f} "
            res_str += "| \n"
        else:
            res_str += "============================================================================================= \n"
            res_str += "================================== Average best metric ====================================== \n"
            avg_dict = value
            for avg_key, avg_value in avg_dict.items():
                if avg_key == 'dataset_dict':
                    for sub_key, sub_value in avg_value.items():
                        res_str += f"| {sub_key}: {float(sub_value):.4f} | \n"
                elif avg_key not in ['pred', 'label'] and isinstance(avg_value, (int, float, np.number)):
                    res_str += f"| avg {avg_key}: {float(avg_value):.4f} | \n"
    res_str += "============================================================================================="
    return res_str

# 修复2：扩展get_test_metrics，返回acc_real/acc_fake/mAP/f1等详细指标（严格匹配JSON数据格式，无兜底）
def get_test_metrics(y_pred, y_true, img_names):
    # 内部辅助函数：计算视频级/身份级指标（基于JSON的pair_id格式，无兜底）
    def get_video_metrics(image, pred, label):
        result_dict = {}
        new_label = []
        new_pred = []

        # 遍历所有样本，按身份分组（从pair_id中提取身份标识）
        for item in np.transpose(np.stack((image, pred, label)), (1, 0)):
            img_name = item[0]
            pred_score = float(item[1])
            true_label = int(item[2])

            # 从img_name中提取身份（匹配JSON的pair_id格式：real_xxx_xxx / fake_xxx_xxx）
            if "_" in img_name:
                # 分割出身份标识（忽略augmented/original后缀）
                parts = img_name.split("_")
                if parts[0] == "real":
                    # real_identity_original/augmented → 提取identity
                    identity = parts[1]
                elif parts[0] == "fake":
                    # fake_sourceId_targetId → 提取sourceId_targetId作为身份对标识
                    identity = f"{parts[1]}_{parts[2]}"
                else:
                    identity = img_name  # 兜底保留完整名称（无兜底，仅兼容异常格式）
            else:
                identity = img_name

            # 按身份分组存储
            if identity not in result_dict:
                result_dict[identity] = []
            result_dict[identity].append((pred_score, true_label))

        # 对每个身份组计算平均分数和标签
        for identity, samples in result_dict.items():
            pred_sum = sum([s[0] for s in samples])
            label_sum = sum([s[1] for s in samples])
            sample_count = len(samples)

            # 计算该身份的平均预测分数和标签（无兜底，sample_count必>0）
            avg_pred = pred_sum / sample_count
            avg_label = 1 if label_sum / sample_count >= 0.5 else 0

            new_pred.append(avg_pred)
            new_label.append(avg_label)

        # 严格校验：必须有两类样本才能计算AUC（无兜底，直接报错暴露问题）
        unique_labels = np.unique(new_label)
        if len(unique_labels) < 2:
            raise ValueError(f"视频级/身份级标签类别单一（仅包含{unique_labels}），无法计算AUC/EER")

        # 计算视频级AUC和EER
        fpr, tpr, thresholds = metrics.roc_curve(new_label, new_pred)
        v_auc = metrics.auc(fpr, tpr)
        fnr = 1 - tpr
        v_eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]

        return v_auc, v_eer

    # -------------------------- 严格数据预处理（无兜底） --------------------------
    # 维度压缩（确保y_pred为一维数组）
    y_pred = y_pred.squeeze()
    if y_pred.ndim != 1:
        raise ValueError(f"y_pred维度错误，期望1维，实际{y_pred.ndim}维")

    # 标签格式化（确保为0/1整数）
    y_true = y_true.astype(int)
    y_true[y_true >= 1] = 1
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true与y_pred长度不匹配，y_true:{len(y_true)}, y_pred:{len(y_pred)}")

    # 严格校验：标签必须包含两类（无兜底，直接报错）
    unique_labels = np.unique(y_true)
    if len(unique_labels) < 2:
        raise ValueError(f"帧级标签类别单一（仅包含{unique_labels}），无法计算分类指标")

    # -------------------------- 计算核心帧级指标（无兜底） --------------------------
    fpr, tpr, thresholds = metrics.roc_curve(y_true, y_pred, pos_label=1)
    auc = metrics.auc(fpr, tpr)
    fnr = 1 - tpr
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    ap = metrics.average_precision_score(y_true, y_pred)

    # 计算分类准确率（阈值0.5）
    prediction_class = (y_pred > 0.5).astype(int)
    correct = (prediction_class == y_true).sum().item()
    acc = correct / len(prediction_class)

    # 计算真实/伪造样本的细分准确率
    real_idx = np.where(y_true == 0)[0]
    fake_idx = np.where(y_true == 1)[0]
    if len(real_idx) == 0:
        raise ValueError("无真实样本（label=0），无法计算acc_real")
    if len(fake_idx) == 0:
        raise ValueError("无伪造样本（label=1），无法计算acc_fake")

    acc_real = (prediction_class[real_idx] == y_true[real_idx]).sum() / len(real_idx)
    acc_fake = (prediction_class[fake_idx] == y_true[fake_idx]).sum() / len(fake_idx)

    # 计算F1分数（无兜底，确保类别完整）
    f1 = metrics.f1_score(y_true, prediction_class)

    # 单类别场景下mAP与AP一致
    mAP = ap

    # 计算平均预测概率和默认阈值
    prob = np.mean(y_pred)
    prob_threshold = 0.5  # 对齐分类阈值，更合理

    # -------------------------- 计算视频级/身份级指标（无兜底） --------------------------
    # 严格校验img_names非空且长度匹配
    if not isinstance(img_names, list) or len(img_names) == 0:
        raise ValueError("img_names为空列表，无法计算视频级指标")
    if len(img_names) != len(y_pred):
        raise ValueError(f"img_names与y_pred长度不匹配，img_names:{len(img_names)}, y_pred:{len(y_pred)}")

    # 计算视频级AUC（无兜底，依赖get_video_metrics内部校验）
    if type(img_names[0]) is not list:
        v_auc, _ = get_video_metrics(img_names, y_pred, y_true)
    else:
        v_auc = auc

    # -------------------------- 组装并返回所有指标 --------------------------
    return {
        'acc': acc, 'auc': auc, 'eer': eer, 'ap': ap,
        'pred': y_pred, 'video_auc': v_auc, 'label': y_true,
        'acc_real': acc_real, 'acc_fake': acc_fake, 'mAP': mAP, 'f1': f1,
        'prob': prob, 'prob_threshold': prob_threshold
    }