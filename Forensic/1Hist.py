import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import traceback

# ==================== 全局配置（新增SVG/PNG输出兼容） ====================
# 输入输出路径配置
INPUT_CSV_FOLDER = "freq"  # CSV文件所在文件夹
OUTPUT_FOLDER = "./1Hist"  # 结果保存到1Hist文件夹
TARGET_CSV_PREFIXES = ['MegaFaceFTM', 'MegaFaceIDI', 'MegaFaceLCR']  # 需要处理的CSV前缀
# 仅保留pred_prob和sim两列
TARGET_COLUMNS = ['pred_prob', 'sim']

# SCI论文级绘图配置（优化PDF/SVG/PNG输出，兼容负数显示）
plt.rcParams['font.family'] = ['Arial', 'Times New Roman']
plt.rcParams['axes.unicode_minus'] = False  # 关键：确保负号正常显示
plt.rcParams['figure.dpi'] = 300  # 保证图像清晰度
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['lines.linewidth'] = 2.0
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['pdf.fonttype'] = 42  # 避免PDF中文字体嵌入问题
plt.rcParams['ps.fonttype'] = 42

# 配色（区分真实/伪造样本）
COLOR_REAL = '#1f77b4'  # real-real样本（true_label=0）
COLOR_FAKE = '#ff7f0e'  # real-fake样本（true_label=1）


# ==================== 核心辅助函数 ====================
def create_output_folder(folder_path):
    """创建输出文件夹（不存在则创建）"""
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"创建输出文件夹成功：{folder_path}")
    else:
        print(f"输出文件夹已存在：{folder_path}")


def load_and_clean_csv_data(folder_path, target_prefixes, target_columns):
    """加载并清洗CSV数据（保留true_label和文件中存在的目标列，兼容正负数值）"""
    all_dfs = []
    found_files = []
    # 记录所有文件中实际存在的目标列（避免因部分列缺失跳过文件）
    existing_columns = ['true_label']

    # 遍历文件夹中的CSV文件
    for filename in os.listdir(folder_path):
        if filename.endswith(".csv"):
            # 筛选指定前缀的文件
            for prefix in target_prefixes:
                if filename.startswith(prefix):
                    csv_path = os.path.join(folder_path, filename)
                    print(f"正在读取文件：{csv_path}")
                    try:
                        # 读取CSV（自动适配编码，跳过错误行）
                        try:
                            df = pd.read_csv(csv_path, sep=',', header=0, encoding='gbk', on_bad_lines='skip')
                        except:
                            df = pd.read_csv(csv_path, sep=',', header=0, encoding='utf-8', on_bad_lines='skip')

                        # 清洗列名（统一小写、去除空格/特殊字符、替换下划线）
                        df.columns = [str(col).strip().lower().replace(' ', '_').replace('-', '_') for col in
                                      df.columns]

                        # 核心检查：true_label必须存在，否则跳过文件
                        if 'true_label' not in df.columns:
                            print(f"警告：文件 {filename} 缺少核心列true_label，跳过该文件")
                            continue

                        # 筛选当前文件中存在的目标列（不再因部分列缺失跳过文件）
                        available_cols = [col for col in target_columns if col in df.columns]
                        if not available_cols:
                            print(f"警告：文件 {filename} 无任何目标列，跳过该文件")
                            continue

                        # 更新全局存在的列列表
                        for col in available_cols:
                            if col not in existing_columns:
                                existing_columns.append(col)

                        # 转换数据类型（兼容正负数值）并去除空值
                        df['true_label'] = pd.to_numeric(df['true_label'], errors='coerce')
                        for col in available_cols:
                            df[col] = pd.to_numeric(df[col], errors='coerce')  # 兼容正负浮点数
                        df = df.dropna(subset=['true_label'] + available_cols)

                        # 仅保留需要的列
                        df = df[['true_label'] + available_cols]
                        all_dfs.append(df)
                        found_files.append(filename)
                        print(f"成功加载 {filename}：有效行数={len(df)}，可用列={available_cols}")
                        break
                    except Exception as e:
                        print(f"读取文件 {filename} 失败：{str(e)}")
                        continue

    if not all_dfs:
        raise FileNotFoundError(f"未找到符合条件的CSV文件（前缀：{target_prefixes}）")

    # 合并所有数据（填充缺失列的NaN）
    merged_df = pd.concat(all_dfs, ignore_index=True, sort=False)
    # 只保留有数据的列
    merged_df = merged_df[existing_columns]

    # 打印数据统计（包含正负数值范围）
    print(f"\n合并后总数据量：{len(merged_df)}")
    print(f"real-real样本（true_label=0）数量：{len(merged_df[merged_df['true_label']==0])}")
    print(f"real-fake样本（true_label=1）数量：{len(merged_df[merged_df['true_label']==1])}")
    print(f"所有文件中实际存在的目标列：{existing_columns[1:]}")

    # 打印每列的数值范围（验证正负数值）
    for col in existing_columns[1:]:
        col_min = merged_df[col].min()
        col_max = merged_df[col].max()
        print(f"{col} 数值范围：[{col_min:.6f}, {col_max:.6f}]")

    return merged_df, existing_columns[1:]


def plot_column_histogram_to_multiformat(df, column_name, output_folder):
    """绘制指定列的直方图（兼容正负数值，bin=100）并保存为PDF/SVG/PNG三种格式"""
    # 过滤当前列的空值
    df_valid = df.dropna(subset=[column_name])
    if len(df_valid) == 0:
        print(f"警告：{column_name} 列无有效数据，跳过绘图")
        return

    # 分离real-real和real-fake样本的列值（兼容正负数值）
    values_real_real = df_valid[df_valid['true_label'] == 0][column_name].values
    values_real_fake = df_valid[df_valid['true_label'] == 1][column_name].values

    # 跳过无数据的类别
    if len(values_real_real) == 0 and len(values_real_fake) == 0:
        print(f"警告：{column_name} 列无有效样本数据，跳过绘图")
        return

    # 创建画布（优化多格式输出尺寸）
    fig, ax = plt.subplots(figsize=(8, 6))

    # 绘制直方图（bin=100，密度归一化，兼容正负数值）
    plot_kwargs = {
        'bins': 100,
        'alpha': 0.6,
        'density': True,
        'edgecolor': 'black',
        'linewidth': 0.5,
        'rwidth': 0.9
    }
    if len(values_real_real) > 0:
        ax.hist(values_real_real, color=COLOR_REAL, label='real-real', **plot_kwargs)
    if len(values_real_fake) > 0:
        ax.hist(values_real_fake, color=COLOR_FAKE, label='real-fake', **plot_kwargs)

    # 取消绘制均值辅助线，删除对应代码块

    # 设置坐标轴（兼容正负数值，自动适配范围并留边距）
    col_min = df_valid[column_name].min()
    col_max = df_valid[column_name].max()
    margin = (col_max - col_min) * 0.05  # 增加5%边距，避免柱子贴边
    ax.set_xlim([col_min - margin, col_max + margin])
    ax.set_xlabel(f'Similarity', fontsize=12, fontweight='normal')
    ax.set_ylabel('Probability Density', fontsize=12, fontweight='normal')
    ax.legend(frameon=False, loc='best')
    ax.grid(True, alpha=0.3, color='lightgray', linewidth=0.5)

    # 调整布局（避免各类格式文件裁剪）
    plt.tight_layout(pad=1.0)

    # 定义保存通用参数
    save_kwargs = {
        'dpi': 300,
        'bbox_inches': 'tight',
        'facecolor': 'white',
        'edgecolor': 'none',
        'transparent': False
    }

    # 1. 保存为PDF格式
    pdf_path = os.path.join(output_folder, f"{column_name}_histogram.pdf")
    plt.savefig(pdf_path, format='pdf', **save_kwargs)
    print(f"✅ PDF格式已保存：{pdf_path}")

    # 2. 保存为SVG格式（矢量图，无失真，适合编辑）
    svg_path = os.path.join(output_folder, f"{column_name}_histogram.svg")
    plt.savefig(svg_path, format='svg', **save_kwargs)
    print(f"✅ SVG格式已保存：{svg_path}")

    # 3. 保存为PNG格式（位图，高清，适合直接插入文档）
    png_path = os.path.join(output_folder, f"{column_name}_histogram.png")
    plt.savefig(png_path, format='png', **save_kwargs)
    print(f"✅ PNG格式已保存：{png_path}")

    plt.close(fig)


# ==================== 主流程 ====================
def main():
    try:
        # 1. 创建输出文件夹
        create_output_folder(OUTPUT_FOLDER)

        # 2. 加载并清洗CSV数据（获取实际可用的列）
        merged_df, available_columns = load_and_clean_csv_data(INPUT_CSV_FOLDER, TARGET_CSV_PREFIXES, TARGET_COLUMNS)

        # 3. 为每个可用列绘制直方图（保存为PDF/SVG/PNG）
        if not available_columns:
            print("警告：无任何可用的目标列，跳过绘图")
        else:
            print(f"\n开始绘制 {len(available_columns)} 个列的直方图...")
            for col in available_columns:
                print(f"\n正在绘制 {col} 列的直方图...")
                plot_column_histogram_to_multiformat(merged_df, col, OUTPUT_FOLDER)

        print("\n=== 所有任务完成！===")
        print(f"📁 所有图像文件已保存至：{os.path.abspath(OUTPUT_FOLDER)}")
    except Exception as e:
        print(f"\n处理过程中出现错误：{str(e)}")
        print(f"详细错误信息：\n{traceback.format_exc()}")
        exit(1)


if __name__ == "__main__":
    main()