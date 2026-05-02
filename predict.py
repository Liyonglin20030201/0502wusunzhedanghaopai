# -*- coding: utf-8 -*-
"""
预测模块
加载训练好的模型，对单张或多张图片进行预测
"""

import os
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from config import config
from model import create_model


class LicensePlatePredictor:
    """
    车牌分类预测器
    加载训练好的模型，提供预测功能
    """

    def __init__(self, model_path, device=None, use_improved=False):
        """
        初始化预测器
        Args:
            model_path: 模型文件路径 (.pth 或 .pt 文件)
            device: 推理设备（cuda/cpu），默认自动选择
            use_improved: 是否使用改进版模型结构
        """
        # 设备设置
        self.device = device if device else config.device

        # 加载模型检查点
        self.checkpoint = self._load_checkpoint(model_path)

        # 从检查点中提取配置
        self.model_config = self.checkpoint.get('config', {})
        self.class_names = self.model_config.get('class_names', config.class_names)

        # 获取图像预处理参数
        self.img_height = self.model_config.get('img_height', config.img_height)
        self.img_width = self.model_config.get('img_width', config.img_width)
        self.img_channels = self.model_config.get('img_channels', config.img_channels)
        self.normalize_mean = self.model_config.get('normalize_mean', config.normalize_mean)
        self.normalize_std = self.model_config.get('normalize_std', config.normalize_std)

        # 创建模型
        self.num_classes = len(self.class_names)
        self.model = create_model(
            num_classes=self.num_classes,
            use_improved=use_improved,
            img_channels=self.img_channels
        )

        # 加载模型权重
        self._load_model_weights(self.checkpoint)

        # 将模型移动到设备并设置为评估模式
        self.model = self.model.to(self.device)
        self.model.eval()

        # 创建图像预处理变换
        self.transform = self._create_transform()

        print(f"预测器初始化完成！")
        print(f"  模型路径: {model_path}")
        print(f"  设备: {self.device}")
        print(f"  类别: {self.class_names}")
        print(f"  图像尺寸: {self.img_height}x{self.img_width}")

    def _load_checkpoint(self, model_path):
        """
        加载模型检查点
        Args:
            model_path: 模型文件路径
        Returns:
            checkpoint: 检查点字典
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        # 加载模型，兼容不同设备之间的加载
        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=False
        )

        return checkpoint

    def _load_model_weights(self, checkpoint):
        """
        加载模型权重
        Args:
            checkpoint: 检查点字典
        """
        # 检查点中是否包含 'state_dict'
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            # 可能直接保存的是模型权重
            state_dict = checkpoint

        # 加载权重
        try:
            self.model.load_state_dict(state_dict)
        except RuntimeError as e:
            # 如果失败，尝试去掉可能的前缀问题（如DataParallel保存的模型）
            # 有时模型会以 'module.' 前缀保存
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    name = k[7:]  # 去掉 'module.' 前缀
                else:
                    name = k
                new_state_dict[name] = v

            try:
                self.model.load_state_dict(new_state_dict)
            except RuntimeError:
                    # 如果还是失败，尝试严格加载为False（忽略不匹配的层）
                    print("警告: 模型结构与权重不完全匹配，将尝试非严格加载...")
                    self.model.load_state_dict(state_dict, strict=False)

    def _create_transform(self):
        """
        创建图像预处理变换
        Returns:
            transform: 组合后的变换
        """
        return transforms.Compose([
            # 调整图像大小
            transforms.Resize((self.img_height, self.img_width)),
            # 转换为Tensor
            transforms.ToTensor(),
            # 归一化（使用训练时的参数
            transforms.Normalize(mean=self.normalize_mean, std=self.normalize_std)
        ])

    def preprocess_image(self, image):
        """
        预处理单张图像
        Args:
            image: PIL Image 或 图像路径
        Returns:
            image_tensor: 预处理后的图像Tensor (1, C, H, W)
        """
        # 如果是字符串（图像路径）
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"图像文件不存在: {image}")
            image = Image.open(image).convert('RGB')

        # 确保是PIL Image
        if not isinstance(image, Image.Image):
            raise TypeError("图像必须是PIL Image或图像路径字符串")

        # 转换为RGB（如果不是的话）
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # 应用变换
        image_tensor = self.transform(image)

        # 添加batch维度 (C, H, W) -> (1, C, H, W)
        image_tensor = image_tensor.unsqueeze(0)

        return image_tensor

    def predict(self, image, return_probs=False, topk=1):
        """
        对单张图像进行预测
        Args:
            image: PIL Image 或 图像路径
            return_probs: 是否返回所有类别的概率
            topk: 返回前k个预测结果
        Returns:
            如果 return_probs=False: (predicted_class, predicted_idx, confidence)
            如果 return_probs=True: (predicted_class, predicted_idx, confidence, all_probs)
            其中 all_probs 是字典 {class_name: probability
        """
        # 预处理图像
        image_tensor = self.preprocess_image(image)
        image_tensor = image_tensor.to(self.device)

        # 关闭梯度计算，加速推理
        with torch.no_grad():
            # 前向传播
            outputs = self.model(image_tensor)

            # 计算概率（Softmax）
            probs = F.softmax(outputs, dim=1)

            # 获取top-k预测
            top_probs, top_indices = torch.topk(probs, k=min(topk, self.num_classes), dim=1)

            # 获取最可能的预测
            predicted_idx = top_indices[0][0].item()
            predicted_class = self.class_names[predicted_idx]
            confidence = top_probs[0][0].item()

        if return_probs:
                # 构建所有类别的概率字典
                all_probs = {
                    self.class_names[i]: probs[0][i].item()
                    for i in range(self.num_classes)
                }
                # 按概率排序
                all_probs = dict(sorted(all_probs.items(), key=lambda x: x[1], reverse=True))

                return predicted_class, predicted_idx, confidence, all_probs
        else:
            return predicted_class, predicted_idx, confidence

    def predict_batch(self, images, return_probs=False):
        """
        批量预测
        Args:
            images: 图像列表，每个元素可以是PIL Image或图像路径
            return_probs: 是否返回所有类别的概率
        Returns:
            results: 预测结果列表，每个元素是一个字典
        """
        results = []

        for image in images:
            if return_probs:
                pred_class, pred_idx, conf, all_probs = self.predict(
                    image, return_probs=True
                )
                results.append({
                    'predicted_class': pred_class,
                    'predicted_idx': pred_idx,
                    'confidence': conf,
                    'all_probs': all_probs
                })
            else:
                pred_class, pred_idx, conf = self.predict(
                    image, return_probs=False
                )
                results.append({
                    'predicted_class': pred_class,
                    'predicted_idx': pred_idx,
                    'confidence': conf
                })

        return results

    def get_model_info(self):
        """
        获取模型信息
        Returns:
            info: 模型信息字典
        """
        info = {
            'class_names': self.class_names,
            'num_classes': self.num_classes,
            'img_size': (self.img_height, self.img_width),
            'img_channels': self.img_channels,
            'device': str(self.device),
            'best_val_acc': self.checkpoint.get('best_val_acc', None),
            'epoch': self.checkpoint.get('epoch', None)
        }
        return info


def load_predictor(model_path, device=None, use_improved=False):
    """
    便捷函数：加载预测器
    Args:
        model_path: 模型文件路径
        device: 推理设备
        use_improved: 是否使用改进版模型
    Returns:
        predictor: LicensePlatePredictor 实例
    """
    return LicensePlatePredictor(model_path, device, use_improved)


def predict_single_image(model_path, image_path, device=None, use_improved=False):
    """
    便捷函数：预测单张图像
    Args:
        model_path: 模型文件路径
        image_path: 图像路径
        device: 推理设备
        use_improved: 是否使用改进版模型
    Returns:
        预测结果
    """
    predictor = LicensePlatePredictor(model_path, device, use_improved)
    return predictor.predict(image_path, return_probs=True)


if __name__ == "__main__":
    # 测试代码
    print("测试预测模块...")

    # 检查是否有测试模型
    test_model_path = "./checkpoints/best_model.pth"

    if not os.path.exists(test_model_path):
        print(f"\n测试模型不存在: {test_model_path}")
        print("跳过预测模块语法检查通过！")
    else:
        # 测试加载预测器
        print("\n1. 测试加载预测器:")
        predictor = LicensePlatePredictor(test_model_path)

        # 打印模型信息
        info = predictor.get_model_info()
        print(f"   模型信息: {info}")

        # 检查是否有测试图像
        import glob
        test_images = glob.glob("./dataset/*/*.jpg") + glob.glob("./dataset/*/*.png")

        if test_images:
            print(f"\n2. 测试单张图像预测:")
            test_image = test_images[0]
            print(f"   测试图像: {test_image}")

            # 预测
            pred_class, pred_idx, conf, all_probs = predictor.predict(
                test_image, return_probs=True
            )

            print(f"   预测结果:")
            print(f"     类别: {pred_class}")
            print(f"     索引: {pred_idx}")
            print(f"     置信度: {conf:.4f} ({conf*100:.2f}%)")
            print(f"     所有类别概率:")
            for cls, prob in all_probs.items():
                print(f"       {cls}: {prob:.4f} ({prob*100:.2f}%)")
        else:
            print("\n未找到测试图像，跳过预测测试")

    print("\n预测模块测试完成！")
