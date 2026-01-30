import os
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, accuracy_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight

def calculate_eer(fpr, tpr, thresholds):
    """更严谨的EER计算方法（行业通用）"""
    fnr = 1 - tpr

    # 找到FPR和FNR交叉点的前后阈值
    cross_idx = None
    for i in range(len(fpr) - 1):
        if (fpr[i] - fnr[i]) * (fpr[i + 1] - fnr[i + 1]) <= 0:
            cross_idx = i
            break

    if cross_idx is None:
        eer = np.min(np.abs(fpr - fnr))
        return round(eer, 2)  # 保留两位小数

    # 线性插值计算精准EER
    x1, y1 = fpr[cross_idx], fnr[cross_idx]
    x2, y2 = fpr[cross_idx + 1], fnr[cross_idx + 1]

    k = (y1 - x1) / ((x2 - x1) - (y2 - y1)) if ((x2 - x1) - (y2 - y1)) != 0 else 0.5
    eer = x1 + k * (x2 - x1)

    return np.clip(round(eer, 2), 0.0, 1.0)  # 保留两位小数

def calculate_class_accuracies(y_true, y_pred):
    """
    计算分类准确率：整体ACC、ACC_real（真实样本/label=0）、ACC_fake（伪造样本/label=1）
    保留两位小数
    """
    # 计算整体ACC
    acc = round(accuracy_score(y_true, y_pred), 2)

    # 拆分真实样本（label=0）和伪造样本（label=1）
    real_mask = (y_true == 0)
    y_true_real = y_true[real_mask]
    y_pred_real = y_pred[real_mask]

    fake_mask = (y_true == 1)
    y_true_fake = y_true[fake_mask]
    y_pred_fake = y_pred[fake_mask]

    # 计算ACC_real（避免空数组报错）
    if len(y_true_real) > 0:
        acc_real = round(accuracy_score(y_true_real, y_pred_real), 2)
    else:
        acc_real = 0.0

    # 计算ACC_fake（避免空数组报错）
    if len(y_true_fake) > 0:
        acc_fake = round(accuracy_score(y_true_fake, y_pred_fake), 2)
    else:
        acc_fake = 0.0

    return acc, acc_real, acc_fake

def compute_metrics_for_dataset(df, dataset_name):
    """计算单个MegaFace数据集的指标，新增详细分布打印"""
    # 校验数据有效性
    if df['true_label'].nunique() < 2:
        raise ValueError(f"{dataset_name} 仅包含单一标签，无法计算分类指标")

    y_true = df['true_label'].values
    y_prob = df['probability'].values

    # 打印关键分布信息（排查核心）
    print(f"\n===== {dataset_name} 数据分布详情 =====")
    print(f"1. 真实标签（true_label）分布：")
    print(f"   真实对（0）样本数：{len(y_true[y_true==0])}，伪造对（1）样本数：{len(y_true[y_true==1])}")
    print(f"2. 预测概率（probability）分布统计：")
    print(f"   均值：{y_prob.mean():.6f}，标准差：{y_prob.std():.6f}")
    print(f"   最小值：{y_prob.min():.6e}，最大值：{y_prob.max():.6f}")  # 科学计数法显示最小值
    print(f"   大于0.5的样本数：{len(y_prob[y_prob>=0.5])}，小于0.5的样本数：{len(y_prob[y_prob<0.5])}")

    # 1. 计算AUC
    auc = round(roc_auc_score(y_true, y_prob), 2)

    # 2. 计算EER
    fpr, tpr, thresholds = roc_curve(y_true, y_prob, pos_label=1)
    eer = calculate_eer(fpr, tpr, thresholds)

    # 3. 计算加权AP
    sample_weights = compute_sample_weight('balanced', y_true)
    ap = round(average_precision_score(y_true, y_prob, pos_label=1, sample_weight=sample_weights), 2)

    # 4. 以0.5为阈值转换预测标签
    y_pred = np.where(y_prob >= 0.5, 1, 0)
    print(f"3. 0.5阈值转换后预测标签（y_pred）分布：")
    print(f"   预测为0（真实对）样本数：{len(y_pred[y_pred==0])}，预测为1（伪造对）样本数：{len(y_pred[y_pred==1])}")

    # 5. 打印混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    print(f"4. 混淆矩阵：")
    print(f"   真实0预测0（真负例）：{cm[0][0]}，真实0预测1（假正例）：{cm[0][1]}")
    print(f"   真实1预测0（假负例）：{cm[1][0]}，真实1预测1（真正例）：{cm[1][1]}")

    # 6. 计算各类准确率
    acc, acc_real, acc_fake = calculate_class_accuracies(y_true, y_pred)

    return {
        'auc': auc,
        'eer': eer,
        'ap': ap,
        'acc': acc,
        'acc_real': acc_real,
        'acc_fake': acc_fake
    }

def clean_column_names(df):
    """清理列名：映射CSV列名到代码所需列名"""
    # 第一步：清理列名中的特殊字符和空格
    df.columns = df.columns.str.strip()
    df.columns = df.columns.str.replace('\n', '').str.replace('\r', '').str.replace('\t', '')
    df.columns = df.columns.str.replace(' ', '').str.replace(',', '')

    # 第二步：映射CSV实际列名到代码所需列名
    column_mapping = {
        'truelabel': 'true_label',
        'TrueLabel': 'true_label',
        'true_label': 'true_label',
        'pred_prob': 'probability',  # 适配CSV中的pred_prob列
        'predprob': 'probability',
        'PROBABILITY': 'probability',
        'Probability': 'probability',
        'probability': 'probability',
        'sim': 'similarity',         # 适配CSV中的sim列
        'SIMILARITY': 'similarity',
        'Similarity': 'similarity',
        'similarity': 'similarity'
    }

    # 只重命名存在的列，避免警告
    existing_mapping = {k: v for k, v in column_mapping.items() if k in df.columns}
    df = df.rename(columns=existing_mapping)

    return df

def generate_statistics_table(df, dataset_name):
    """生成MegaFace数据集统计表格"""
    # 定义标签含义映射
    label_meaning_map = {0: 'real-real', 1: 'fake-real'}

    # 按true_label分组统计
    stats_groups = df.groupby('true_label').agg(
        sample_count=('true_label', 'count'),
        similarity_mean=('similarity', 'mean'),
        similarity_std=('similarity', 'std'),
        similarity_min=('similarity', 'min'),
        similarity_max=('similarity', 'max')
    ).reset_index()

    # 添加数据集名称和标签含义
    stats_groups['dataset'] = dataset_name
    stats_groups['label_meaning'] = stats_groups['true_label'].map(label_meaning_map)

    # 调整列顺序
    output_columns = ['dataset', 'true_label', 'label_meaning', 'sample_count',
                      'similarity_mean', 'similarity_std', 'similarity_min', 'similarity_max']
    stats_table = stats_groups[output_columns]

    # 数值型列保留两位小数
    numeric_columns = ['similarity_mean', 'similarity_std', 'similarity_min', 'similarity_max']
    for col in numeric_columns:
        stats_table[col] = stats_table[col].round(2)

    return stats_table

def main():
    # 1. 固定目标文件夹：仅处理 freq
    target_folder = 'freq'
    # 2. 固定目标数据集：仅处理 MegaFace 系列
    mega_datasets = ['MegaFaceFTM', 'MegaFaceIDI', 'MegaFaceLCR']

    # 3. 初始化结果容器
    all_metrics_results = []
    all_statistics_tables = []

    # 4. 校验 freq 文件夹是否存在
    full_folder_path = os.path.join(os.getcwd(), target_folder)
    if not os.path.exists(full_folder_path):
        print(f"错误：freq 文件夹不存在，路径：{full_folder_path}")
        return

    print("=" * 120)
    print("开始处理 freq 文件夹下的 MegaFace 系列 CSV 文件")
    print("=" * 120)

    # 5. 遍历 freq 文件夹下的所有 CSV 文件
    for csv_filename in os.listdir(full_folder_path):
        if not csv_filename.endswith('.csv'):
            continue

        # 仅匹配 MegaFace 系列数据集
        matched_dataset = None
        for dataset_name in mega_datasets:
            if csv_filename.startswith(dataset_name):
                matched_dataset = dataset_name
                break
        if not matched_dataset:
            continue

        csv_full_path = os.path.join(full_folder_path, csv_filename)
        print(f"\n----------------------------------------")
        print(f"正在处理文件：{csv_filename}")
        print(f"对应数据集：{matched_dataset}")
        print(f"文件路径：{csv_full_path}")

        # 6. 读取 CSV（适配8列结构，兼容科学计数法）
        try:
            # 适配你的CSV列名：8列
            column_names = ['pair_id', 'image1_path', 'image2_path', 'true_label',
                           'pred_prob', 'sim', 'sim_prob', 'cos_sim']
            df = pd.read_csv(
                csv_full_path,
                sep=None,          # 自动识别分隔符（空格/制表符/逗号）
                engine='python',
                encoding='utf-8-sig',
                skipinitialspace=True,
                quotechar='"',
                names=column_names,
                header=0,
                on_bad_lines='skip',
                dtype={            # 显式指定类型，确保科学计数法解析正确
                    'true_label': int,
                    'pred_prob': float,
                    'sim': float,
                    'sim_prob': float,
                    'cos_sim': float
                }
            )
        except Exception as e1:
            try:
                column_names = ['pair_id', 'image1_path', 'image2_path', 'true_label',
                               'pred_prob', 'sim', 'sim_prob', 'cos_sim']
                df = pd.read_csv(
                    csv_full_path,
                    sep='\t',
                    encoding='gbk',
                    skipinitialspace=True,
                    quotechar='"',
                    names=column_names,
                    header=0,
                    on_bad_lines='skip',
                    dtype={
                        'true_label': int,
                        'pred_prob': float,
                        'sim': float,
                        'sim_prob': float,
                        'cos_sim': float
                    }
                )
            except Exception as e2:
                print(f"错误：无法读取该 CSV 文件，跳过。错误信息：{str(e2)[:100]}")
                continue

        # 7. 验证列数
        if len(df.columns) != 8:
            print(f"警告：列拆分失败，实际列数：{len(df.columns)}，跳过该文件")
            continue

        # 8. 清理列名
        df = clean_column_names(df)

        # 9. 校验必要列
        required_cols = ['true_label', 'probability', 'similarity']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"警告：缺少必要列：{missing_cols}，跳过该文件")
            continue

        # 10. 数据类型转换（二次确保，兼容科学计数法）
        try:
            df['true_label'] = pd.to_numeric(df['true_label'], downcast='integer', errors='coerce')
            df['probability'] = pd.to_numeric(df['probability'], downcast='float', errors='coerce')
            df['similarity'] = pd.to_numeric(df['similarity'], downcast='float', errors='coerce')
        except Exception as e:
            print(f"警告：数据类型转换失败，跳过该文件。错误信息：{str(e)[:50]}")
            continue

        # 11. 数据清洗
        df = df.dropna(subset=required_cols).drop_duplicates()
        if len(df) == 0:
            print(f"警告：无有效数据，跳过该文件")
            continue
        print(f"数据清洗完成，有效样本数：{len(df)}")

        # 12. 计算所有指标（含详细分布打印）
        try:
            metrics = compute_metrics_for_dataset(df, matched_dataset)
        except ValueError as e:
            print(f"警告：无法计算指标，跳过该文件。错误信息：{str(e)}")
            continue

        # 13. 整理指标结果
        metrics_row = {
            'dataset': matched_dataset,
            'filename': csv_filename,
            'auc': metrics['auc'],
            'eer': metrics['eer'],
            'ap': metrics['ap'],
            'acc': metrics['acc'],
            'acc_real': metrics['acc_real'],
            'acc_fake': metrics['acc_fake']
        }
        all_metrics_results.append(metrics_row)

        # 14. 生成统计表格
        stats_table = generate_statistics_table(df, matched_dataset)
        all_statistics_tables.append(stats_table)

    # 15. 合并结果为 DataFrame
    if all_metrics_results:
        metrics_df = pd.DataFrame(all_metrics_results)
    else:
        metrics_df = pd.DataFrame(columns=['dataset', 'filename', 'auc', 'eer', 'ap', 'acc', 'acc_real', 'acc_fake'])
        print("\n警告：未获取到任何有效指标结果")

    if all_statistics_tables:
        final_statistics_table = pd.concat(all_statistics_tables, ignore_index=True)
    else:
        final_statistics_table = pd.DataFrame(columns=['dataset', 'true_label', 'label_meaning',
                                                       'sample_count', 'similarity_mean', 'similarity_std',
                                                       'similarity_min', 'similarity_max'])
        print("\n警告：未获取到任何有效统计表格结果")

    # 16. 输出结果表格
    print("\n" + "=" * 120)
    print("freq 文件夹 MegaFace 检测指标汇总（含ACC、ACC_real、ACC_fake）")
    print("=" * 120)
    print(metrics_df.to_string(index=False))

    print("\n" + "=" * 100)
    print("freq 文件夹 MegaFace 数据集统计详情")
    print("=" * 100)
    print(final_statistics_table.to_string(index=False))

    # 17. 保存结果到文件（前缀区分 freq 专用）
    metrics_df.to_csv("freq_megaface_detection_metrics.csv", index=False, encoding='gbk')
    metrics_df.to_excel("freq_megaface_detection_metrics.xlsx", index=False, engine='openpyxl',
                        sheet_name='MegaFace 指标汇总')

    final_statistics_table.to_csv("freq_megaface_dataset_statistics.csv", index=False, encoding='gbk')
    final_statistics_table.to_excel("freq_megaface_dataset_statistics.xlsx", index=False, engine='openpyxl',
                                    sheet_name='MegaFace 统计详情')

    print("\n" + "=" * 80)
    print("文件保存完成")
    print(f"指标表格保存至：freq_megaface_detection_metrics.csv / .xlsx")
    print(f"统计表格保存至：freq_megaface_dataset_statistics.csv / .xlsx")

if __name__ == "__main__":
    main()