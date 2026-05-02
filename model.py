# -*- coding: utf-8 -*-
"""
CNN模型定义模块
实现一个轻量级的卷积神经网络，用于车牌分类（清晰/污损/遮挡）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import config


class SimpleCNN(nn.Module):
    """
    简单的卷积神经网络
    结构：输入 -> 卷积块1 -> 卷积块2 -> 卷积块3 -> 全连接层 -> 输出
    设计原则：轻量、快速、适合分类任务
    """

    def __init__(self, num_classes=3, img_channels=3, model_config=None):
        """
        初始化模型
        Args:
            num_classes: 分类类别数
            img_channels: 输入图像通道数（3为RGB）
            model_config: 模型配置字典，如 None 则使用默认配置
        """
        super(SimpleCNN, self).__init__()

        # 使用提供的配置或默认配置
        if model_config is None:
            model_config = config.model

        # 提取配置参数
        conv_channels = model_config.get("conv_channels", [32, 64, 128])
        kernel_size = model_config.get("kernel_size", 3)
        pool_size = model_config.get("pool_size", 2)
        fc_hidden_dims = model_config.get("fc_hidden_dims", [256, 128])
        dropout_rate = model_config.get("dropout_rate", 0.5)

        # ==================== 卷积层部分 ====================
        # 卷积块：卷积 -> BatchNorm -> ReLU -> 池化
        # 注意：kernel_size=3, padding=1 可以保持特征图大小不变

        # 第一个卷积块
        # 输入: (batch_size, 3, H, W)
        # 输出: (batch_size, conv_channels[0], H/2, W/2)
        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels=img_channels,
                out_channels=conv_channels[0],
                kernel_size=kernel_size,
                padding=kernel_size // 2,  # 保持尺寸不变
                stride=1
            ),
            nn.BatchNorm2d(conv_channels[0]),  # 批归一化，加速训练
            nn.ReLU(inplace=True),              # 激活函数
            nn.MaxPool2d(kernel_size=pool_size, stride=pool_size)  # 池化，尺寸减半
        )

        # 第二个卷积块
        # 输入: (batch_size, conv_channels[0], H/2, W/2)
        # 输出: (batch_size, conv_channels[1], H/4, W/4)
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                in_channels=conv_channels[0],
                out_channels=conv_channels[1],
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                stride=1
            ),
            nn.BatchNorm2d(conv_channels[1]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_size, stride=pool_size)
        )

        # 第三个卷积块
        # 输入: (batch_size, conv_channels[1], H/4, W/4)
        # 输出: (batch_size, conv_channels[2], H/8, W/8)
        self.conv3 = nn.Sequential(
            nn.Conv2d(
                in_channels=conv_channels[1],
                out_channels=conv_channels[2],
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                stride=1
            ),
            nn.BatchNorm2d(conv_channels[2]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_size, stride=pool_size)
        )

        # 存储卷积层输出通道数，用于计算全连接层输入维度
        self.last_conv_channels = conv_channels[-1]
        self.pool_size = pool_size
        self.num_conv_layers = len(conv_channels)

        # ==================== 全连接层部分 ====================
        # 全连接层输入维度需要根据图像大小计算
        # 经过3次池化（每次减半），特征图大小为 H/(2^3) x W/(2^3)
        # 展平后的维度 = 通道数 * 特征图高度 * 特征图宽度

        # 先通过一个dummy forward来计算全连接层输入维度
        # 这样即使图像尺寸改变也能自动适应
        self._initialize_fc_layers(
            fc_hidden_dims=fc_hidden_dims,
            num_classes=num_classes,
            dropout_rate=dropout_rate
        )

    def _get_flatten_size(self, img_height, img_width, img_channels=3):
        """
        计算卷积层输出的展平维度
        Args:
            img_height: 输入图像高度
            img_width: 输入图像宽度
            img_channels: 输入图像通道数
        Returns:
            flatten_size: 展平后的维度
        """
        # 创建一个dummy输入来计算输出维度
        dummy_input = torch.zeros(1, img_channels, img_height, img_width)

        # 逐层计算
        x = self.conv1(dummy_input)
        x = self.conv2(x)
        x = self.conv3(x)

        # 展平后的维度
        flatten_size = x.view(1, -1).size(1)
        return flatten_size

    def _initialize_fc_layers(self, fc_hidden_dims, num_classes, dropout_rate):
        """
        初始化全连接层
        Args:
            fc_hidden_dims: 全连接隐藏层维度列表
            num_classes: 输出类别数
            dropout_rate: Dropout比率
        """
        # 计算展平后的维度（使用配置中的图像尺寸）
        flatten_size = self._get_flatten_size(
            img_height=config.img_height,
            img_width=config.img_width,
            img_channels=config.img_channels
        )

        # 构建全连接层列表
        fc_layers = []
        input_dim = flatten_size

        # 添加隐藏层
        for hidden_dim in fc_hidden_dims:
            fc_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),  # 批归一化
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate)     # Dropout防止过拟合
            ])
            input_dim = hidden_dim

        # 添加输出层
        fc_layers.append(nn.Linear(input_dim, num_classes))

        # 将全连接层组合为Sequential
        self.fc = nn.Sequential(*fc_layers)

    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入Tensor，形状 (batch_size, 3, H, W)
        Returns:
            logits: 模型输出（未经过Softmax），形状 (batch_size, num_classes)
        """
        # 卷积层部分
        x = self.conv1(x)  # 第1个卷积块
        x = self.conv2(x)  # 第2个卷积块
        x = self.conv3(x)  # 第3个卷积块

        # 展平：从 (batch_size, C, H, W) 到 (batch_size, C*H*W)
        x = x.view(x.size(0), -1)

        # 全连接层部分
        logits = self.fc(x)

        return logits

    def _forward_impl(self, x):
        """
        内部前向传播实现（与forward相同，为了兼容某些PyTorch版本）
        """
        return self.forward(x)


class SimpleCNNv2(nn.Module):
    """
    改进版CNN：增加残差连接
    可选：如果想让模型更强一点，可以使用这个版本
    """

    def __init__(self, num_classes=3, img_channels=3, base_channels=32, dropout_rate=0.5):
        """
        初始化改进版模型
        Args:
            num_classes: 分类类别数
            img_channels: 输入图像通道数
            base_channels: 基础通道数
            dropout_rate: Dropout比率
        """
        super(SimpleCNNv2, self).__init__()

        # 初始卷积层
        self.conv1 = nn.Sequential(
            nn.Conv2d(img_channels, base_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        # 残差块1
        self.conv2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        # 残差块2
        self.conv3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        # 全局平均池化
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # 全连接层
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_channels * 4, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        """前向传播"""
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.avg_pool(x)
        x = self.fc(x)
        return x


def create_model(num_classes=None, use_improved=False, **kwargs):
    """
    工厂函数：创建模型实例
    Args:
        num_classes: 类别数，默认使用config中的值
        use_improved: 是否使用改进版模型（带残差连接）
        **kwargs: 其他传递给模型的参数
    Returns:
        model: 模型实例
    """
    if num_classes is None:
        num_classes = config.num_classes

    if use_improved:
        model = SimpleCNNv2(num_classes=num_classes, **kwargs)
    else:
        model = SimpleCNN(num_classes=num_classes, **kwargs)

    return model


if __name__ == "__main__":
    # 测试代码
    print("测试模型定义...")

    # 创建模型
    print("\n1. 创建基础版模型:")
    model = create_model(num_classes=3)
    print(f"   模型结构:\n{model}")

    # 计算模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n   总参数量: {total_params:,}")
    print(f"   可训练参数量: {trainable_params:,}")

    # 测试前向传播
    print("\n2. 测试前向传播:")
    batch_size = 4
    dummy_input = torch.randn(batch_size, config.img_channels, config.img_height, config.img_width)
    print(f"   输入形状: {dummy_input.shape}")

    # 将模型设为评估模式
    model.eval()
    with torch.no_grad():
        output = model(dummy_input)
    print(f"   输出形状: {output.shape}")
    print(f"   输出示例 (第1个样本): {output[0]}")

    # 测试改进版模型
    print("\n3. 创建改进版模型:")
    model_v2 = create_model(num_classes=3, use_improved=True)
    total_params_v2 = sum(p.numel() for p in model_v2.parameters())
    print(f"   改进版总参数量: {total_params_v2:,}")

    print("\n模型测试完成！")
