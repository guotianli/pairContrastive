import os
import pickle
import numpy as np
from scipy.stats import gaussian_kde

# ==================== 全局配置（复用原配置，仅保留核心必要项） ====================
KDE_MODEL_SAVE_DIR = "./2PDF"  # 读取之前生成的sim列KDE模型
EPSILON = 1e-10  # 防止除零


# ==================== 核心辅助函数（复用原代码，无修改） ====================
def rebuild_kde_model_from_pkl(data_type="sim", save_dir=KDE_MODEL_SAVE_DIR):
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


def calculate_lr_and_log10lr(target_score, hd_kde, hp_kde):
    """计算单个相似度值的似然比(LR)和log10(LR)（复用原逻辑，适配单个值输入）"""
    # 适配单个值（原代码支持数组，此处兼容单个标量）
    target_scores = np.array([target_score]) if not isinstance(target_score, np.ndarray) else target_score

    pdf_hp = hp_kde.evaluate(target_scores)  # Hp的概率密度（real-fake）
    pdf_hd = hd_kde.evaluate(target_scores)  # Hd的概率密度（real-real）

    lr_value = (pdf_hp + EPSILON) / (pdf_hd + EPSILON)  # 防止除零
    log10lr_value = np.log10(lr_value)
    log10lr_value = np.clip(log10lr_value, -10, 10)  # 限制范围避免极端值

    # 提取单个结果（方便交互式展示）
    return float(lr_value[0]), float(log10lr_value[0])


# ==================== 交互式输入核心函数 ====================
def interactive_lr_calculator():
    """交互式相似度输入 → 输出似然比，支持多次输入"""
    print("=" * 60)
    print("          相似度 → 似然比（LR）交互式计算器")
    print("=" * 60)
    print("说明：1. 输入有效的数字（整数/小数，支持正负）作为相似度值")
    print("      2. 输入 'q' 或 'quit' 退出程序")
    print("      3. 依赖 ./2PDF 目录下的 global_sim_silverman_bandwidth_kde.pkl 模型")
    print("=" * 60 + "\n")

    # 第一步：加载KDE模型（仅加载一次，提升效率）
    try:
        print("正在加载KDE模型（Hp: real-fake / Hd: real-real）...")
        kde_model_data = rebuild_kde_model_from_pkl(data_type="sim")
        hd_kde = kde_model_data['hd_kde']
        hp_kde = kde_model_data['hp_kde']
        print("✅ KDE模型加载成功！\n")
    except FileNotFoundError as e:
        print(f"❌ 初始化失败：{str(e)}")
        return
    except Exception as e:
        print(f"❌ 初始化失败：未知错误 - {str(e)}")
        return

    # 第二步：循环接收用户输入
    while True:
        # 获取用户输入
        user_input = input("请输入相似度值（输入q退出）：").strip()

        # 退出条件判断
        if user_input.lower() in ['q', 'quit']:
            print("\n👋 程序退出，感谢使用！")
            break

        # 无效输入过滤（非数字）
        try:
            similarity_value = float(user_input)
        except ValueError:
            print("⚠️  无效输入！请输入有效的数字（整数/小数），或输入q退出。\n")
            continue

        # 第三步：计算似然比
        try:
            lr, log10lr = calculate_lr_and_log10lr(similarity_value, hd_kde, hp_kde)
        except Exception as e:
            print(f"⚠️  计算失败：{str(e)}\n")
            continue

        # 第四步：输出结果（附带法医学解读）
        print("-" * 40)
        print(f"输入相似度值：{similarity_value}")
        print(f"似然比（LR）：{lr:.6f}")
        print(f"log10(LR)：{log10lr:.6f}")
        print("-" * 40)
        # 结果解读（复用原代码的法医学逻辑）
        if log10lr > 0:
            interpretation = "支持控方假设（Hp）：样本更可能是伪造图像"
        elif log10lr < 0:
            interpretation = "支持辩方假设（Hd）：样本更可能是真实图像"
        else:
            interpretation = "无足够证据区分：无法判断真实/伪造图像"
        print(f"结果解读：{interpretation}")
        print("-" * 40 + "\n")


# ==================== 主流程 ====================
if __name__ == "__main__":
    interactive_lr_calculator()