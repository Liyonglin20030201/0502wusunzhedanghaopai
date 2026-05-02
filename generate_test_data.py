# -*- coding: utf-8 -*-
"""
生成模拟测试数据
用于测试训练代码是否能正常运行
"""

import os
import random
from PIL import Image, ImageDraw, ImageFont


def generate_clear_plate(index, output_dir, size=(200, 100)):
    """
    生成清晰车牌图片（模拟）
    """
    # 创建白色背景
    img = Image.new('RGB', size, color='white')
    draw = ImageDraw.Draw(img)

    # 绘制蓝色边框（模拟车牌边框）
    draw.rectangle([5, 5, size[0]-5, size[1]-5], outline='blue', width=3)

    # 生成随机车牌号码
    provinces = ['京', '沪', '粤', '苏', '浙', '鲁', '川', '鄂']
    letters = 'ABCDEFGHJKLMNPQRSTUVWXYZ'
    numbers = '0123456789'

    plate_num = random.choice(provinces)
    plate_num += random.choice(letters)
    for _ in range(5):
        plate_num += random.choice(numbers + letters)

    # 绘制车牌号码（黑色文字）
    try:
        # 尝试使用系统字体
        font = ImageFont.truetype("simhei.ttf", 40)
    except:
        # 如果没有中文字体，使用默认字体
        font = ImageFont.load_default()

    # 计算文本位置使其居中
    bbox = draw.textbbox((0, 0), plate_num, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (size[0] - text_width) // 2
    y = (size[1] - text_height) // 2

    draw.text((x, y), plate_num, fill='black', font=font)

    # 保存图片
    output_path = os.path.join(output_dir, f'clear_{index:04d}.jpg')
    img.save(output_path, 'JPEG')

    return output_path


def generate_dirty_plate(index, output_dir, size=(200, 100)):
    """
    生成污损车牌图片（模拟）
    """
    # 先生成清晰车牌
    img = Image.new('RGB', size, color='white')
    draw = ImageDraw.Draw(img)

    # 绘制边框
    draw.rectangle([5, 5, size[0]-5, size[1]-5], outline='blue', width=3)

    # 生成车牌号码（部分模糊）
    provinces = ['京', '沪', '粤', '苏', '浙', '鲁', '川', '鄂']
    letters = 'ABCDEFGHJKLMNPQRSTUVWXYZ'
    numbers = '0123456789'

    plate_num = random.choice(provinces)
    plate_num += random.choice(letters)
    for _ in range(5):
        plate_num += random.choice(numbers + letters)

    try:
        font = ImageFont.truetype("simhei.ttf", 40)
    except:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), plate_num, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (size[0] - text_width) // 2
    y = (size[1] - text_height) // 2

    draw.text((x, y), plate_num, fill='black', font=font)

    # 添加污损效果
    # 1. 添加随机污渍
    for _ in range(random.randint(10, 30)):
        stain_x = random.randint(0, size[0])
        stain_y = random.randint(0, size[1])
        stain_size = random.randint(5, 20)
        stain_color = random.choice(['gray', 'brown', 'darkgray', 'black'])
        draw.ellipse(
            [stain_x, stain_y, stain_x + stain_size, stain_y + stain_size],
            fill=stain_color,
            outline=stain_color
        )

    # 2. 添加划痕
    for _ in range(random.randint(2, 8)):
        x1 = random.randint(0, size[0])
        y1 = random.randint(0, size[1])
        x2 = random.randint(0, size[0])
        y2 = random.randint(0, size[1])
        draw.line([(x1, y1), (x2, y2)], fill='gray', width=random.randint(1, 3))

    # 保存图片
    output_path = os.path.join(output_dir, f'dirty_{index:04d}.jpg')
    img.save(output_path, 'JPEG')

    return output_path


def generate_occluded_plate(index, output_dir, size=(200, 100)):
    """
    生成遮挡车牌图片（模拟）
    """
    # 先生成清晰车牌
    img = Image.new('RGB', size, color='white')
    draw = ImageDraw.Draw(img)

    # 绘制边框
    draw.rectangle([5, 5, size[0]-5, size[1]-5], outline='blue', width=3)

    # 生成车牌号码
    provinces = ['京', '沪', '粤', '苏', '浙', '鲁', '川', '鄂']
    letters = 'ABCDEFGHJKLMNPQRSTUVWXYZ'
    numbers = '0123456789'

    plate_num = random.choice(provinces)
    plate_num += random.choice(letters)
    for _ in range(5):
        plate_num += random.choice(numbers + letters)

    try:
        font = ImageFont.truetype("simhei.ttf", 40)
    except:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), plate_num, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (size[0] - text_width) // 2
    y = (size[1] - text_height) // 2

    draw.text((x, y), plate_num, fill='black', font=font)

    # 添加遮挡效果
    num_occlusions = random.randint(1, 3)
    occlusion_types = ['rectangle', 'circle', 'sticker']

    for _ in range(num_occlusions):
        occ_type = random.choice(occlusion_types)

        if occ_type == 'rectangle':
            # 矩形遮挡（模拟贴纸、纸张等）
            occ_x = random.randint(10, size[0] - 50)
            occ_y = random.randint(10, size[1] - 30)
            occ_w = random.randint(30, 80)
            occ_h = random.randint(20, 50)
            occ_color = random.choice(['white', 'gray', 'black', 'red', 'blue'])
            draw.rectangle([occ_x, occ_y, occ_x + occ_w, occ_y + occ_h],
                           fill=occ_color, outline=occ_color)

        elif occ_type == 'circle':
            # 圆形遮挡（模拟污渍、污点）
            occ_x = random.randint(10, size[0] - 30)
            occ_y = random.randint(10, size[1] - 30)
            occ_r = random.randint(15, 40)
            occ_color = random.choice(['gray', 'brown', 'black'])
            draw.ellipse([occ_x, occ_y, occ_x + occ_r, occ_y + occ_r],
                        fill=occ_color, outline=occ_color)

        elif occ_type == 'sticker':
            # 模拟贴纸（带边框的矩形）
            occ_x = random.randint(10, size[0] - 60)
            occ_y = random.randint(10, size[1] - 40)
            occ_w = random.randint(40, 70)
            occ_h = random.randint(25, 35)
            # 白色背景 + 黑色边框
            draw.rectangle([occ_x, occ_y, occ_x + occ_w, occ_y + occ_h],
                           fill='white', outline='black', width=2)
            # 贴纸上可能有文字（简化为画几条线）
            for i in range(3):
                line_y = occ_y + 8 + i * 8
                draw.line([(occ_x + 5, line_y), (occ_x + occ_w - 5, line_y)],
                         fill='gray', width=2)

    # 保存图片
    output_path = os.path.join(output_dir, f'occluded_{index:04d}.jpg')
    img.save(output_path, 'JPEG')

    return output_path


def main():
    """
    生成测试数据集
    """
    # 目录设置
    base_dir = 'dataset'
    clear_dir = os.path.join(base_dir, 'clear')
    dirty_dir = os.path.join(base_dir, 'dirty')
    occluded_dir = os.path.join(base_dir, 'occluded')

    # 确保目录存在
    for d in [clear_dir, dirty_dir, occluded_dir]:
        os.makedirs(d, exist_ok=True)

    # 每个类别生成的图片数量
    num_per_class = 50  # 可以根据需要调整

    print("="*50)
    print("生成模拟测试数据集")
    print("="*50)
    print(f"\n每个类别生成 {num_per_class} 张图片")
    print(f"图像尺寸: 200x100 像素")

    # 生成清晰车牌
    print(f"\n[1/3] 生成清晰车牌 (clear)...")
    for i in range(num_per_class):
        path = generate_clear_plate(i, clear_dir)
        if (i + 1) % 10 == 0:
            print(f"  已生成 {i+1}/{num_per_class} 张")

    # 生成污损车牌
    print(f"\n[2/3] 生成污损车牌 (dirty)...")
    for i in range(num_per_class):
        path = generate_dirty_plate(i, dirty_dir)
        if (i + 1) % 10 == 0:
            print(f"  已生成 {i+1}/{num_per_class} 张")

    # 生成遮挡车牌
    print(f"\n[3/3] 生成遮挡车牌 (occluded)...")
    for i in range(num_per_class):
        path = generate_occluded_plate(i, occluded_dir)
        if (i + 1) % 10 == 0:
            print(f"  已生成 {i+1}/{num_per_class} 张")

    # 统计
    total_clear = len([f for f in os.listdir(clear_dir) if f.endswith('.jpg')])
    total_dirty = len([f for f in os.listdir(dirty_dir) if f.endswith('.jpg')])
    total_occluded = len([f for f in os.listdir(occluded_dir) if f.endswith('.jpg')])

    print("\n" + "="*50)
    print("数据集生成完成！")
    print("="*50)
    print(f"\n数据集统计:")
    print(f"  清晰车牌 (clear):    {total_clear} 张")
    print(f"  污损车牌 (dirty):    {total_dirty} 张")
    print(f"  遮挡车牌 (occluded): {total_occluded} 张")
    print(f"  总计: {total_clear + total_dirty + total_occluded} 张")
    print(f"\n数据目录: {os.path.abspath(base_dir)}")
    print(f"\n现在可以运行训练命令:")
    print(f"  python main.py --mode train --data_dir ./dataset --epochs 10")


if __name__ == "__main__":
    main()
