import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import traceback

# ==================== 全局配置（仅处理sim列，仅保留原始图相关） ====================
DATA_TYPES = ['sim']  # 仅处理sim列
INPUT_CSV_FOLDER = "freq"
KDE_MODEL_SAVE_DIR = "./2PDF"  # 读取之前生成的sim列KDE模型
OUTPUT_ROOT_FOLDER = "./3LR"  # 输出保存到3LR文件夹
TARGET_CSV_PREFIXES = ['MegaFaceFTM', 'MegaFaceIDI', 'MegaFaceLCR']

# SCI论文配置（保持格式一致）
plt.rcParams['font.family'] = ['Arial', 'Times New Roman']
plt.rcParams['axes.unicode_minus'] = False  # 关键：负号正常显示
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['lines.linewidth'] = 2.0
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

# SCI配色
COLOR_HD = '#1f77b4'  # real-real (Hd)
COLOR_HP = '#ff7f0e'  # real-fake (Hp)
EPSILON = 1e-10  # 防止除零
ORIGINAL_SAMPLE_POINTS = 5000  # 原始采样点数量

# ==================== 核心辅助函数 ====================
def rebuild_kde_model_from_pkl(data_type, save_dir=KDE_MODEL_SAVE_DIR):
    """重建指定列的KDE模型（适配多列PKL文件结构）"""
    kde_model_filename = f"global_{data_type}_silverman_bandwidth_kde.pkl"
    kde_model_path = os.path.join(save_dir, kde_model_filename)
    if not os.path.exists(kde_model_path):
        raise FileNotFoundError(
            f"{data_type} 对应的PKL模型文件不存在：{kde_model_path}\n"
            f"请先运行KDE拟合脚本，确保生成 {kde_model_filename} 文件。"
        )
    with open(kde_model_path, 'rb') as f:
        kde_rebuild_data = pickle.load(f)

    # 适配多列PKL文件的通用结构
    rr_data = kde_rebuild_data['real_real']['sample_data']
    rr_bw = kde_rebuild_data['real_real']['silverman_factor']
    kde_real_real = gaussian_kde(rr_data, bw_method=rr_bw)

    rf_data = kde_rebuild_data['real_fake']['sample_data']
    rf_bw = kde_rebuild_data['real_fake']['silverman_factor']
    kde_real_fake = gaussian_kde(rf_data, bw_method=rf_bw)

    return {
        'hd_kde': kde_real_real,  # Hd: real-real
        'hp_kde': kde_real_fake,  # Hp: real-fake
        'hd_bandwidth': kde_rebuild_data['real_real']['actual_bandwidth'],
        'hp_bandwidth': kde_rebuild_data['real_fake']['actual_bandwidth'],
        'value_range': kde_rebuild_data['real_real']['value_range']
    }

# ==================== 核心函数 ====================
def create_output_folder(folder_path):
    """创建输出文件夹（3LR）"""
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"创建输出文件夹成功：{folder_path}")
    else:
        print(f"输出文件夹已存在：{folder_path}")

def clean_column_names(df, data_type):
    """清理列名（适配多列+变形列名）"""
    df = df.loc[:, ~df.columns.duplicated()]
    # 统一列名格式（兼容多列）
    df.columns = [
        str(col).strip().lower().replace(' ', '_').replace('/', '_').replace('-', '_')
        for col in df.columns
    ]
    # 多列映射字典（兼容各种变形）
    col_mapping = {
        'truelabel': 'true_label',
        'true_label': 'true_label',
        'sim': 'sim',
        'similarity': 'sim',
        'sim_score': 'sim'
    }
    df = df.rename(columns=col_mapping)

    # 校验核心列
    required_cols = ['true_label', data_type]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV缺少核心列：{missing_cols}，当前列名：{df.columns.tolist()}")

    # 数据类型转换和缺失值处理（兼容正负数值）
    df['true_label'] = pd.to_numeric(df['true_label'], errors='coerce')
    df[data_type] = pd.to_numeric(df[data_type], errors='coerce')
    df = df.dropna(subset=['true_label', data_type])

    # 过滤无限值（兼容正负数值）
    df = df[np.isfinite(df[data_type])]
    return df

def calculate_lr_and_log10lr(target_scores, hd_kde, hp_kde):
    """计算似然比(LR)和log10(LR)（兼容正负数值）"""
    pdf_hp = hp_kde.evaluate(target_scores)  # Hp的概率密度（real-fake）
    pdf_hd = hd_kde.evaluate(target_scores)  # Hd的概率密度（real-real）
    lr_array = (pdf_hp + EPSILON) / (pdf_hd + EPSILON)  # 防止除零
    log10lr_array = np.log10(lr_array)
    log10lr_array = np.clip(log10lr_array, -10, 10)  # 限制范围避免极端值
    return lr_array, log10lr_array

def load_target_csv_data(data_type, folder_path=INPUT_CSV_FOLDER, target_prefixes=TARGET_CSV_PREFIXES):
    """加载并合并目标CSV数据（仅处理sim列）"""
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"CSV文件夹不存在：{folder_path}")
    all_dfs = []
    found_prefixes = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".csv"):
            for prefix in target_prefixes:
                if filename.startswith(prefix):
                    csv_path = os.path.join(folder_path, filename)
                    print(f"正在读取文件：{csv_path}")
                    try:
                        # 读取CSV（自动适配编码，跳过错误行）
                        try:
                            df = pd.read_csv(
                                csv_path,
                                sep=',',
                                header=0,
                                encoding='gbk',
                                skipinitialspace=True,
                                on_bad_lines='skip'
                            )
                        except Exception as e:
                            print(f"读取文件 {filename} 失败，尝试备用编码：{str(e)}")
                            df = pd.read_csv(
                                csv_path,
                                sep=None,
                                engine='python',
                                header=0,
                                encoding='utf-8',
                                skipinitialspace=True,
                                on_bad_lines='skip'
                            )
                        # 清理列名并校验sim列
                        df = clean_column_names(df, data_type)
                        df['target_data'] = df[data_type].copy().squeeze()
                        df['dataset'] = os.path.splitext(filename)[0]
                        keep_cols = ['dataset', 'true_label', data_type, 'target_data']
                        df = df[keep_cols]
                        all_dfs.append(df)
                        if prefix not in found_prefixes:
                            found_prefixes.append(prefix)
                        print(f"成功加载文件：{filename}，有效行数：{len(df)}")
                        break
                    except Exception as e:
                        print(f"⚠️  读取文件 {filename} 失败：{str(e)}，跳过该文件")
                        continue
    if not all_dfs:
        raise FileNotFoundError(
            f"在文件夹 {folder_path} 中未找到以以下前缀开头的有效CSV文件：\n"
            f"{', '.join(target_prefixes)}"
        )
    missing_prefixes = [p for p in target_prefixes if p not in found_prefixes]
    if missing_prefixes:
        print(f"警告：未找到以以下前缀开头的CSV文件：{', '.join(missing_prefixes)}")
    merged_df = pd.concat(all_dfs, ignore_index=True)
    return merged_df

def plot_original_tippett(df, data_type, output_root_folder):
    """绘制唯一的原始Tippett图（纯原始数据，无任何平滑、插值、滤波）"""
    hd_log10lr = df[df['true_label'] == 0]['log10LR'].values
    hp_log10lr = df[df['true_label'] == 1]['log10LR'].values
    x_min = -10
    x_max = 10

    # 仅计算原始CDF，无任何后续处理
    x_range_original = np.linspace(x_min, x_max, ORIGINAL_SAMPLE_POINTS)

    def calc_gt_cdf(data, x_range):
        return np.array([np.mean(data > x) * 100 for x in x_range])

    hd_cdf_original = calc_gt_cdf(hd_log10lr, x_range_original)
    hp_cdf_original = calc_gt_cdf(hp_log10lr, x_range_original)

    # 绘图（纯原始数据，无任何优化）
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_range_original, hd_cdf_original, color=COLOR_HD, label='Hd: real-real', linewidth=2, antialiased=True)
    ax.plot(x_range_original, hp_cdf_original, color=COLOR_HP, label='Hp: real-fake', linewidth=2, antialiased=True)
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.7, linewidth=1.5)

    # sim列专属标签
    ax.set_xlabel(f'log$_{10}$(Likelihood Ratio)', fontsize=12)
    ax.set_ylabel('Proportion of cases (%)', fontsize=12)
    ax.set_ylim([0, 100])
    ax.set_xlim([x_min, x_max])
    ax.legend(frameon=False, loc='best')
    ax.grid(True, alpha=0.3, color='lightgray', linewidth=0.5)
    plt.tight_layout()

    # 保存原始图到3LR文件夹
    tippett_original_png = os.path.join(output_root_folder, f"sim_tippett_plot_original.png")
    tippett_original_svg = os.path.join(output_root_folder, f"sim_tippett_plot_original.svg")
    plt.savefig(tippett_original_png, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(tippett_original_svg, format='svg', bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"\n原始无处理Tippett图已保存至：{tippett_original_png}, {tippett_original_svg}")
    plt.close(fig)

# ==================== 单数据类型处理流程（仅保留原始图相关） ====================
def process_single_data_type(data_type):
    """处理sim列，仅计算LR并绘制原始Tippett图"""
    create_output_folder(OUTPUT_ROOT_FOLDER)
    print(f"\n=== 开始处理 {data_type} 类型数据 ===")
    print(f"正在从PKL文件重建 {data_type} 类型KDE模型（Hp/Hd）...")
    try:
        kde_model_data = rebuild_kde_model_from_pkl(data_type)
    except FileNotFoundError as e:
        print(f"⚠️  跳过 {data_type} 处理：{str(e)}")
        return

    hd_kde = kde_model_data['hd_kde']
    hp_kde = kde_model_data['hp_kde']
    print(f"成功加载 {data_type} 类型KDE模型。")

    print(f"正在加载并合并目标MegaFace CSV数据（按前缀筛选，{data_type}类型）...")
    try:
        merged_df = load_target_csv_data(data_type)
    except Exception as e:
        print(f"⚠️  跳过 {data_type} 处理：加载CSV数据失败 - {str(e)}")
        return

    print(f"正在计算LR和log10LR...")
    target_scores = merged_df['target_data'].values
    lr_array, log10lr_array = calculate_lr_and_log10lr(target_scores, hd_kde, hp_kde)
    merged_df['LR'] = lr_array
    merged_df['log10LR'] = log10lr_array
    merged_df = merged_df.drop(columns=['target_data'])

    # 保存LR结果（可选，保留以便后续分析）
    output_csv_path = os.path.join(OUTPUT_ROOT_FOLDER, f"sim_lr_results.csv")
    merged_df.to_csv(output_csv_path, index=False, encoding='utf-8')
    print(f"sim列LR结果已保存至：{output_csv_path}")
    print(f"处理样本总数：{len(merged_df)}")
    print(f"Hd (real-real) 样本数：{len(merged_df[merged_df['true_label']==0])}")
    print(f"Hp (real-fake) 样本数：{len(merged_df[merged_df['true_label']==1])}")

    # 仅绘制原始Tippett图
    plot_original_tippett(merged_df, data_type, OUTPUT_ROOT_FOLDER)
    print(f"\n{data_type} 类型任务处理完成！所有结果已保存至 '{OUTPUT_ROOT_FOLDER}' 文件夹。")

# ==================== 主流程（仅处理sim列，仅输出原始图） ====================
def main():
    try:
        data_type = 'sim'
        try:
            process_single_data_type(data_type)
            print(f"\n=== sim列处理完成！===")
        except Exception as e:
            print(f"\n❌ 处理 {data_type} 时出错：{str(e)}")
            print(f"详细错误：{traceback.format_exc()}")

        # 简化版解读
        print("\n=== 法医学LR结果解读 ===")
        print(f"1. LR > 1 （log10LR > 0）：支持控方假设（Hp），即样本更可能是伪造图像")
        print(f"2. LR < 1 （log10LR < 0）：支持辩方假设（Hd），即样本更可能是真实图像")
        print(f"3. LR = 1 （log10LR = 0）：无足够证据区分两类假设")
        print(f"\n核心输出：原始Tippett图已保存至 {OUTPUT_ROOT_FOLDER} 文件夹。")

    except Exception as e:
        print(f"\n处理过程中出现致命错误：{str(e)}")
        print(f"详细错误堆栈：\n{traceback.format_exc()}")
        exit(1)

if __name__ == "__main__":
    main()