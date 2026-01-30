import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

# ==================== 配置Matplotlib（符合SCI论文规范，无中文，高清输出） ====================
plt.rcParams['font.family'] = ['Arial', 'Times New Roman']
plt.rcParams['axes.unicode_minus'] = False  # 关键：确保负号正常显示
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['lines.linewidth'] = 2.0
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['pdf.fonttype'] = 42  # 避免PDF字体嵌入问题
plt.rcParams['ps.fonttype'] = 42

# ==================== SCI论文合规配色 ====================
COLOR_REAL_REAL = '#1f77b4'  # 真实-真实图像对颜色
COLOR_REAL_FAKE = '#ff7f0e'  # 真实-伪造图像对颜色
HIST_ALPHA = 0.4  # 直方图透明度

# ==================== 全局配置（支持多列处理） ====================
TARGET_FOLDER = "./freq"  # 输入文件夹（存放MegaFace系列CSV）
OUTPUT_FOLDER = "./2PDF"  # 输出文件夹（保存图表与模型，固定为2PDF）
EPSILON = 1e-10  # 防止计算过程中出现除以0的情况
# 仅保留pred_prob和sim两列
TARGET_COLUMNS = ['pred_prob', 'sim']
HIST_BINS = 100  # 固定直方图bin数为100
# 处理的MegaFace数据集子集
TARGET_DATASETS = ['MegaFaceLCR', 'MegaFaceIDI', 'MegaFaceFTM']


# ==================== 辅助函数：列名智能清理（兼容多列+变形列名） ====================
def clean_column_names(df):
    """清理列名：智能匹配多列（兼容空格/大小写/截断/拼写错误）"""
    # 第一步：基础清洗（去空格/制表符/逗号，转小写）
    df.columns = [str(col).strip().lower().replace('\t', '').replace(',', '').replace(' ', '_') for col in df.columns]

    # 第二步：多列映射（兼容各种变形）
    column_mapping = {
        # 核心标签列
        'truelabel': 'true_label',
        'true_label': 'true_label',
        # pred_prob 相关
        'pred_prob': 'pred_prob',
        'predprob': 'pred_prob',
        'predict_prob': 'pred_prob',
        # sim 相关
        'sim': 'sim',
        'similarity': 'sim',
        'sim_score': 'sim',
        # sim_prob 相关（保留映射但不再处理该列）
        'sim_prob': 'sim_prob',
        'simprob': 'sim_prob',
        'sim_probability': 'sim_prob',
        # cos_sim 相关（保留映射但不再处理该列）
        'cos_sim': 'cos_sim',
        'cossim': 'cos_sim',
        'cosine_sim': 'cos_sim',
        # euclidean_sim 相关（保留映射但不再处理该列）
        'euclidean_sim': 'euclidean_sim',
        'euclideansim': 'euclidean_sim',
        'euclidean': 'euclidean_sim',  # 兼容简写
        'euclid_sim': 'euclidean_sim',
        # pearson_sim 相关（保留映射但不再处理该列）
        'pearson_sim': 'pearson_sim',
        'pearsonsim': 'pearson_sim',
        'pearson': 'pearson_sim',  # 兼容简写
        'pearson_s': 'pearson_sim'
    }

    # 应用映射（只映射存在的列）
    df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})
    return df


# ==================== 核心函数：绘制指定列的图表 + 保存PKL ====================
def build_column_pdf_and_plot_with_hist(all_merged_df, column_name, save_dir):
    """
    绘制指定列的全局数据集：直方图 + Silverman带宽KDE拟合，保存对应PKL模型
    兼容正负数值，支持多列批量处理
    """
    print(f"\n=== 开始处理列：{column_name} ===")
    # 步骤1：提取指定列数据
    try:
        data_real_real = all_merged_df[all_merged_df['true_label'] == 0][column_name].values
        data_real_fake = all_merged_df[all_merged_df['true_label'] == 1][column_name].values
    except KeyError:
        print(f"⚠️  全局数据中缺少 {column_name} 列，跳过该列处理。")
        return None

    # 过滤缺失值、无限值（兼容正负数值）
    data_real_real = data_real_real[np.isfinite(data_real_real)]
    data_real_fake = data_real_fake[np.isfinite(data_real_fake)]

    # 校验数据量
    if len(data_real_real) == 0 or len(data_real_fake) == 0:
        print(f"⚠️  过滤缺失值后，{column_name} 某类数据样本量为0，跳过该列处理。")
        return None

    # 打印列数值范围（验证正负数值）
    col_min = min(np.min(data_real_real), np.min(data_real_fake))
    col_max = max(np.max(data_real_real), np.max(data_real_fake))
    print(f"  {column_name} 数值范围：[{col_min:.6f}, {col_max:.6f}]")
    print(f"  real-real样本量：{len(data_real_real)} | real-fake样本量：{len(data_real_fake)}")

    # 步骤2：Silverman带宽构建KDE模型
    kde_real_real = gaussian_kde(data_real_real)
    kde_real_fake = gaussian_kde(data_real_fake)
    # 计算实际带宽值
    bw_rr = kde_real_real.factor
    bw_rf = kde_real_fake.factor
    std_rr = np.std(data_real_real) if len(data_real_real) > 1 else 1e-5
    std_rf = np.std(data_real_fake) if len(data_real_fake) > 1 else 1e-5
    actual_bw_rr = bw_rr * std_rr
    actual_bw_rf = bw_rf * std_rf
    print(f"  real-real Silverman带宽：{actual_bw_rr:.6f}（系数：{bw_rr:.4f}）")
    print(f"  real-fake Silverman带宽：{actual_bw_rf:.6f}（系数：{bw_rf:.4f}）")

    # 步骤3：生成x轴数据（适配正负数值范围，增加5%边距）
    margin = (col_max - col_min) * 0.05
    x_min = col_min - margin
    x_max = col_max + margin
    x_range = np.linspace(x_min, x_max, 1000)

    # 步骤4：计算KDE概率密度值
    pdf_real_real = kde_real_real(x_range)
    pdf_real_fake = kde_real_fake(x_range)

    # 步骤5：绘制图表（兼容正负数值）
    fig, ax = plt.subplots(figsize=(8, 6))

    # 绘制归一化直方图（bin=100，兼容正负数值）
    ax.hist(data_real_real, bins=HIST_BINS, alpha=HIST_ALPHA, color=COLOR_REAL_REAL,
            label='real-real', density=True, edgecolor='white', linewidth=0.5)
    ax.hist(data_real_fake, bins=HIST_BINS, alpha=HIST_ALPHA, color=COLOR_REAL_FAKE,
            label='real-fake', density=True, edgecolor='white', linewidth=0.5)

    # 绘制KDE拟合曲线
    ax.plot(x_range, pdf_real_real, color=COLOR_REAL_REAL,
            label='real-real (KDE)', linewidth=2.0)
    ax.plot(x_range, pdf_real_fake, color=COLOR_REAL_FAKE,
            label='real-fake (KDE)', linewidth=2.0)

    # KDE曲线下填充
    ax.fill_between(x_range, pdf_real_real, alpha=0.2, color=COLOR_REAL_REAL)
    ax.fill_between(x_range, pdf_real_fake, alpha=0.2, color=COLOR_REAL_FAKE)

    # 标注带宽信息（适配多列）
    ax.text(0.05, 0.95, f"real-real: Silverman Bandwidth = {actual_bw_rr:.6f}",
            transform=ax.transAxes, fontsize=10, color=COLOR_REAL_REAL, va='top',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    ax.text(0.05, 0.88, f"real-fake: Silverman Bandwidth = {actual_bw_rf:.6f}",
            transform=ax.transAxes, fontsize=10, color=COLOR_REAL_FAKE, va='top',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    ax.text(0.05, 0.81, f"Column: {column_name} | Datasets: {', '.join(TARGET_DATASETS)}",
            transform=ax.transAxes, fontsize=10, color='black', va='top',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    # 设置坐标轴（兼容正负数值）
    ax.set_xlabel(f'Similarity Value ({column_name})', fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_xlim(x_min, x_max)
    ax.legend(frameon=False, loc='best')

    # 添加y轴网格
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5, color='lightgray', axis='y')

    # 保存图表（按列名区分）
    plt.tight_layout()
    img_base_name = f"Global_Mega_{column_name}_silverman_bandwidth_kde_with_hist"
    svg_save_path = os.path.join(save_dir, f"{img_base_name}.svg")
    pdf_save_path = os.path.join(save_dir, f"{img_base_name}.pdf")
    plt.savefig(svg_save_path, format='svg', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(pdf_save_path, format='pdf', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none', transparent=False)

    # 保存PKL模型（按列名区分）
    kde_model_save_path = os.path.join(save_dir, f"global_{column_name}_silverman_bandwidth_kde.pkl")
    kde_rebuild_data = {
        'column_name': column_name,
        'processed_datasets': TARGET_DATASETS,
        'bandwidth_type': 'Silverman',
        'real_real': {
            'sample_data': data_real_real,
            'silverman_factor': bw_rr,
            'actual_bandwidth': actual_bw_rr,
            'value_range': [float(col_min), float(col_max)]
        },
        'real_fake': {
            'sample_data': data_real_fake,
            'silverman_factor': bw_rf,
            'actual_bandwidth': actual_bw_rf,
            'value_range': [float(col_min), float(col_max)]
        }
    }
    with open(kde_model_save_path, 'wb') as f:
        pickle.dump(kde_rebuild_data, f)

    # 打印完成信息
    print(f"  ✅ {column_name} 图表保存：{pdf_save_path}")
    print(f"  ✅ {column_name} PKL模型保存：{kde_model_save_path}")
    plt.close(fig)

    return kde_rebuild_data


# ==================== 辅助函数：从PKL重建指定列的KDE模型 ====================
def rebuild_kde_model_from_pkl(column_name, save_dir=OUTPUT_FOLDER):
    """从保存的PKL文件中重建指定列的Silverman带宽KDE模型"""
    kde_model_path = os.path.join(save_dir, f"global_{column_name}_silverman_bandwidth_kde.pkl")
    if not os.path.exists(kde_model_path):
        raise FileNotFoundError(f"{column_name} 对应的PKL模型文件不存在：{kde_model_path}")

    with open(kde_model_path, 'rb') as f:
        kde_rebuild_data = pickle.load(f)

    rr_data = kde_rebuild_data['real_real']['sample_data']
    rf_data = kde_rebuild_data['real_fake']['sample_data']
    kde_real_real = gaussian_kde(rr_data)
    kde_real_fake = gaussian_kde(rf_data)

    return {
        'column_name': kde_rebuild_data['column_name'],
        'processed_datasets': kde_rebuild_data['processed_datasets'],
        'bandwidth_type': kde_rebuild_data['bandwidth_type'],
        'real_real': {'kde': kde_real_real, 'actual_bandwidth': kde_rebuild_data['real_real']['actual_bandwidth']},
        'real_fake': {'kde': kde_real_fake, 'actual_bandwidth': kde_rebuild_data['real_fake']['actual_bandwidth']}
    }


# ==================== 主流程（支持多列批量处理） ====================
def main():
    # 1. 创建输出文件夹（2PDF）
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
        print(f"输出文件夹 '{OUTPUT_FOLDER}' 创建成功。\n")

    # 2. 校验目标文件夹与CSV文件
    if not os.path.exists(TARGET_FOLDER):
        raise FileNotFoundError(f"目标文件夹 '{TARGET_FOLDER}' 不存在，请放置MegaFace系列CSV文件后再运行。")

    # 查找目标CSV文件
    mega_csv_files = []
    found_datasets = []
    for dataset in TARGET_DATASETS:
        for f in os.listdir(TARGET_FOLDER):
            file_path = os.path.join(TARGET_FOLDER, f)
            if os.path.isfile(file_path) and f.startswith(dataset) and f.endswith(".csv"):
                mega_csv_files.append(f)
                found_datasets.append(dataset)
                break
        else:
            print(f"⚠️  未找到以 '{dataset}' 为前缀的CSV文件，将跳过该数据集")

    if not mega_csv_files:
        raise FileNotFoundError(f"目标文件夹 '{TARGET_FOLDER}' 中未找到MegaFace指定子集的CSV文件。")

    # 3. 加载并合并所有目标CSV数据（容错性增强）
    all_merged_dfs = []
    for csv_filename in mega_csv_files:
        csv_full_path = os.path.join(TARGET_FOLDER, csv_filename)
        try:
            # 读取CSV（自动适配编码，跳过错误行）
            try:
                df = pd.read_csv(csv_full_path, sep=',', encoding='gbk', skipinitialspace=True, on_bad_lines='skip')
            except:
                df = pd.read_csv(csv_full_path, sep=None, engine='python', encoding='utf-8', skipinitialspace=True,
                                 on_bad_lines='skip')

            # 清理列名（智能匹配多列）
            df = clean_column_names(df)

            # 核心校验：true_label必须存在
            if 'true_label' not in df.columns:
                print(f"⚠️  CSV文件 {csv_filename} 缺少 true_label 列，跳过该文件")
                continue

            # 保留有数据的行
            df = df.dropna(subset=['true_label'])
            df['true_label'] = pd.to_numeric(df['true_label'], errors='coerce')

            all_merged_dfs.append(df)
            print(f"✅ 已加载 {csv_filename}，样本量：{len(df)}")
        except Exception as e:
            print(f"❌ 读取 {csv_filename} 失败：{str(e)}，跳过该文件")
            continue

    if not all_merged_dfs:
        raise FileNotFoundError(f"无有效CSV文件可加载，请检查文件格式和列名。")

    # 4. 合并全局数据
    all_merged_df = pd.concat(all_merged_dfs, ignore_index=True, sort=False)
    print(f"\n=== 全局数据合并完成 ===")
    print(f"总样本量：{len(all_merged_df)}")
    print(f"real-real样本量：{len(all_merged_df[all_merged_df['true_label']==0])}")
    print(f"real-fake样本量：{len(all_merged_df[all_merged_df['true_label']==1])}")
    print(f"实际处理的数据集：{', '.join(found_datasets)}")

    # 5. 批量处理所有目标列（仅pred_prob和sim）
    processed_columns = []
    for col in TARGET_COLUMNS:
        result = build_column_pdf_and_plot_with_hist(all_merged_df, col, OUTPUT_FOLDER)
        if result is not None:
            processed_columns.append(col)

    # 6. 打印最终处理结果
    print(f"\n=== 所有处理完成！===")
    print(f"输出目录：{OUTPUT_FOLDER}")
    print(f"成功处理的列：{', '.join(processed_columns)}")
    print(f"每列生成文件：")
    print(f"  - PDF图表：Global_Mega_[列名]_silverman_bandwidth_kde_with_hist.pdf")
    print(f"  - SVG图表：Global_Mega_[列名]_silverman_bandwidth_kde_with_hist.svg")
    print(f"  - PKL模型：global_[列名]_silverman_bandwidth_kde.pkl")


if __name__ == "__main__":
    main()