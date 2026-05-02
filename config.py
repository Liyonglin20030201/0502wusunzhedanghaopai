# -*- coding: utf-8 -*-
"""
配置文件 - 存储所有超参数和配置选项
方便集中管理和修改参数
"""

import torch


class Config:
    """配置类，集中管理所有参数"""

    # ==================== 数据相关配置 ====================
    # 数据目录结构：data_dir/clear/, data_dir/dirty/, data_dir/occluded/
    data_dir = "./dataset"  # 数据根目录，根据实际情况修改

    # 图像尺寸
    img_height = 128  # 图像高度（像素）
    img_width = 128   # 图像宽度（像素）
    img_channels = 3  # 图像通道数（3为RGB彩色）

    # 数据集划分
    train_ratio = 0.8  # 训练集比例，剩余为验证集
    random_seed = 42   # 随机种子，保证结果可复现

    # ==================== 数据增强配置 ====================
    # 训练时的数据增强参数
    augment = {
        "random_horizontal_flip": 0.5,  # 随机水平翻转概率
        "random_rotation_degrees": 10,   # 随机旋转角度范围
        "color_jitter": {
            "brightness": 0.2,   # 亮度变化范围
            "contrast": 0.2,     # 对比度变化范围
            "saturation": 0.2,   # 饱和度变化范围
            "hue": 0.1           # 色调变化范围
        },
        "random_noise_std": 0.05,  # 随机噪声标准差
        "random_occlusion": {
            "enable": True,        # 是否启用随机遮挡
            "max_blocks": 3,       # 最多遮挡块数量
            "block_size_min": 0.05,  # 遮挡块最小比例
            "block_size_max": 0.25   # 遮挡块最大比例
        }
    }

    # 归一化参数（使用ImageNet预训练统计值，也可根据自己的数据集计算）
    normalize_mean = [0.485, 0.456, 0.406]
    normalize_std = [0.229, 0.224, 0.225]

    # ==================== 模型配置 ====================
    model = {
        "conv_channels": [32, 64, 128],  # 各层卷积输出通道数
        "kernel_size": 3,                 # 卷积核大小
        "pool_size": 2,                   # 池化窗口大小
        "fc_hidden_dims": [256, 128],    # 全连接层隐藏层维度
        "dropout_rate": 0.5               # Dropout比率，防止过拟合
    }

    # 类别列表（顺序很重要，与数据集文件夹名称对应）
    class_names = ["clear", "dirty", "occluded"]
    num_classes = len(class_names)

    # ==================== 训练配置 ====================
    batch_size = 32          # 批次大小，根据显存调整
    num_epochs = 25          # 训练轮数
    learning_rate = 0.001    # 学习率
    weight_decay = 1e-4      # 权重衰减（L2正则化）

    # 早停策略（可选）
    early_stopping = {
        "enable": True,       # 是否启用早停
        "patience": 5,        # 容忍多少个epoch没有提升
        "min_delta": 0.001    # 最小提升阈值
    }

    # ==================== 设备配置 ====================
    # 自动选择可用设备：优先GPU，其次CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==================== 保存配置 ====================
    save_dir = "./checkpoints"   # 模型保存目录
    best_model_name = "best_model.pth"   # 最佳模型文件名
    last_model_name = "last_model.pth"   # 最后一轮模型文件名

    # ==================== 日志配置 ====================
    print_freq = 10  # 每多少个batch打印一次训练信息


# 全局配置实例，可直接导入使用
config = Config()
