import os
from PIL import Image


def left_right_concat_same_size(base_dir):
    """
    严格左右拼接：先确保两张图尺寸完全一致，再左右并排（左：原图，右：aug图），均保留原始尺寸无压缩
    """
    for filename in os.listdir(base_dir):
        # 筛选原图（.png结尾，不含_aug后缀）
        if filename.endswith('.png') and not filename.endswith('_aug.png'):
            base_name = os.path.splitext(filename)[0]
            aug_filename = f"{base_name}_aug.png"
            aug_path = os.path.join(base_dir, aug_filename)

            # 仅当增强图存在时执行拼接
            if os.path.exists(aug_path):
                # 打开两张图片，保留原始属性
                img_left = Image.open(os.path.join(base_dir, filename))  # 左侧：原图
                img_right = Image.open(aug_path)  # 右侧：aug图

                # 关键：将右侧aug图调整为与左侧原图完全相同的尺寸（宽高一致），不改变左侧原图
                # 采用LANCZOS插值（最优质的尺寸调整算法，最大程度保留细节，无模糊）
                img_right = img_right.resize((img_left.width, img_left.height), Image.Resampling.LANCZOS)

                # 计算拼接后尺寸：宽度=两图宽度之和（即 2*原图宽度），高度=原图高度（两图已等高等宽）
                concat_width = img_left.width + img_right.width
                concat_height = img_left.height
                concat_image = Image.new('RGB', (concat_width, concat_height))

                # 严格左右粘贴，无重合、无错位，完全对齐
                concat_image.paste(img_left, (0, 0))  # 原图粘贴在左侧（0,0）起始位置
                concat_image.paste(img_right, (img_left.width, 0))  # aug图粘贴在原图右侧，水平无缝衔接

                # 无损保存拼接结果
                save_name = f"{base_name}_perfect_left_right_concat.png"
                save_path = os.path.join(base_dir, save_name)
                concat_image.save(save_path, quality=100)
                print(f"已完成完美左右拼接（尺寸一致无重合），保存为：{save_name}")


if __name__ == "__main__":
    # 替换为你的图片实际存放目录
    image_directory = "./freq/Real"
    left_right_concat_same_size(image_directory)