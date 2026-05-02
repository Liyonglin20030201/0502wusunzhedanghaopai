# -*- coding: utf-8 -*-
"""
数据加载与增强模块
实现从文件夹读取图片、数据集划分、数据增强等功能
"""

import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torchvision.transforms import functional as TF

from config import config


class RandomOcclusion:
    """
    自定义数据增强：随机遮挡
    在图像上随机绘制黑色矩形块，模拟车牌被遮挡的情况
    """

    def __init__(self, max_blocks=3, block_size_min=0.05, block_size_max=0.25, p=0.5):
        """
        初始化参数
        Args:
            max_blocks: 最多遮挡块数量
            block_size_min: 遮挡块最小比例（相对于图像尺寸）
            block_size_max: 遮挡块最大比例
            p: 应用此增强的概率
        """
        self.max_blocks = max_blocks
        self.block_size_min = block_size_min
        self.block_size_max = block_size_max
        self.p = p

    def __call__(self, img):
        """
        应用遮挡增强
        Args:
            img: PIL Image 或 Tensor
        Returns:
            处理后的图像
        """
        if random.random() > self.p:
            return img

        # 转换为PIL Image以便处理
        if isinstance(img, torch.Tensor):
            # 如果是Tensor，先记录原始形状
            is_tensor = True
            # 转换为PIL Image (假设是CHW格式，0-1范围)
            img = TF.to_pil_image(img)
        else:
            is_tensor = False

        width, height = img.size

        # 随机决定遮挡块数量
        num_blocks = random.randint(1, self.max_blocks)

        for _ in range(num_blocks):
            # 随机决定遮挡块大小
            block_w = int(width * random.uniform(self.block_size_min, self.block_size_max))
            block_h = int(height * random.uniform(self.block_size_min, self.block_size_max))

            # 随机决定遮挡块位置
            x = random.randint(0, width - block_w)
            y = random.randint(0, height - block_h)

            # 创建黑色遮挡块
            occlusion = Image.new('RGB', (block_w, block_h), color=(0, 0, 0))

            # 将遮挡块粘贴到原图
            img.paste(occlusion, (x, y))

        # 如果原来是Tensor，转换回去
        if is_tensor:
            img = TF.to_tensor(img)

        return img


class RandomGaussianNoise:
    """
    自定义数据增强：添加高斯噪声
    模拟图像污损、噪声干扰等情况
    """

    def __init__(self, mean=0.0, std=0.05, p=0.5):
        """
        初始化参数
        Args:
            mean: 噪声均值
            std: 噪声标准差
            p: 应用此增强的概率
        """
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, img):
        """
        添加高斯噪声
        Args:
            img: Tensor (0-1范围)
        Returns:
            添加噪声后的Tensor
        """
        if random.random() > self.p:
            return img

        # 确保是Tensor
        if not isinstance(img, torch.Tensor):
            img = TF.to_tensor(img)

        # 生成噪声
        noise = torch.randn_like(img) * self.std + self.mean

        # 添加噪声并截断到[0, 1]范围
        img = torch.clamp(img + noise, 0.0, 1.0)

        return img


class LicensePlateDataset(Dataset):
    """
    车牌数据集类
    从文件夹按类别读取图片，支持数据增强
    """

    def __init__(self, data_dir, class_names, transform=None, is_train=True):
        """
        初始化数据集
        Args:
            data_dir: 数据根目录
            class_names: 类别名称列表，如 ['clear', 'dirty', 'occluded']
            transform: 数据变换/增强
            is_train: 是否为训练集（影响某些增强策略）
        """
        self.data_dir = data_dir
        self.class_names = class_names
        self.transform = transform
        self.is_train = is_train

        # 类别到索引的映射
        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}

        # 加载所有图片路径和标签
        self.image_paths = []
        self.labels = []
        self._load_images()

    def _load_images(self):
        """
        从文件夹加载图片路径和标签
        目录结构：data_dir/class_name/*.jpg (或其他图片格式)
        """
        supported_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')

        for class_name in self.class_names:
            class_dir = os.path.join(self.data_dir, class_name)

            if not os.path.exists(class_dir):
                print(f"警告: 类别目录不存在 {class_dir}")
                continue

            # 遍历目录下的所有图片文件
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(supported_extensions):
                    image_path = os.path.join(class_dir, filename)
                    self.image_paths.append(image_path)
                    self.labels.append(self.class_to_idx[class_name])

        print(f"加载了 {len(self.image_paths)} 张图片，共 {len(self.class_names)} 个类别")

    def __len__(self):
        """返回数据集大小"""
        return len(self.image_paths)

    def __getitem__(self, idx):
        """
        获取单个样本
        Args:
            idx: 样本索引
        Returns:
            image: 处理后的图像Tensor
            label: 标签索引
        """
        image_path = self.image_paths[idx]
        label = self.labels[idx]

        # 读取图片
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"无法读取图片 {image_path}: {e}")
            # 返回一个全黑图片作为替代
            image = Image.new('RGB', (config.img_width, config.img_height), (0, 0, 0))

        # 应用数据变换/增强
        if self.transform:
            image = self.transform(image)

        return image, label


def get_data_transforms(is_train=True):
    """
    获取数据变换组合
    Args:
        is_train: 是否为训练集（训练集有更多增强）
    Returns:
        transform: 组合后的变换
    """
    aug_config = config.augment

    # 基础变换（训练和验证都需要）
    base_transforms = [
        # 调整图像大小
        transforms.Resize((config.img_height, config.img_width)),
        # 转换为Tensor (0-1范围)
        transforms.ToTensor(),
        # 归一化
        transforms.Normalize(mean=config.normalize_mean, std=config.normalize_std)
    ]

    if is_train:
        # 训练集：添加数据增强
        # 正确的增强顺序：
        # 1. Resize（先统一尺寸，避免几何变换后尺寸不一致）
        # 2. 几何变换（翻转、旋转）- 作用于PIL Image
        # 3. 颜色变换（颜色抖动）- 作用于PIL Image
        # 4. ToTensor - 转换为Tensor
        # 5. 像素级变换（噪声、遮挡）- 作用于Tensor
        # 6. Normalize - 归一化

        train_transforms = []

        # 1. 首先调整大小（只做一次！）
        # 这一步放在最前面，确保后续所有变换都在统一尺寸上进行
        train_transforms.append(
            transforms.Resize((config.img_height, config.img_width))
        )

        # 2. 几何变换（翻转、旋转）
        # 这些操作在统一尺寸的PIL Image上进行
        if aug_config.get("random_horizontal_flip", 0) > 0:
            train_transforms.append(
                transforms.RandomHorizontalFlip(p=aug_config["random_horizontal_flip"])
            )

        if aug_config.get("random_rotation_degrees", 0) > 0:
            train_transforms.append(
                transforms.RandomRotation(degrees=aug_config["random_rotation_degrees"])
            )

        # 3. 颜色抖动
        # 颜色变换也在PIL Image上进行，不需要在这之后再Resize
        if aug_config.get("color_jitter"):
            cj = aug_config["color_jitter"]
            train_transforms.append(
                transforms.ColorJitter(
                    brightness=cj.get("brightness", 0),
                    contrast=cj.get("contrast", 0),
                    saturation=cj.get("saturation", 0),
                    hue=cj.get("hue", 0)
                )
            )

        # 4. 转换为Tensor (0-1范围)
        train_transforms.append(transforms.ToTensor())

        # 5. 添加随机噪声（像素级变换，在Tensor上操作）
        if aug_config.get("random_noise_std", 0) > 0:
            train_transforms.append(
                RandomGaussianNoise(
                    mean=0.0,
                    std=aug_config["random_noise_std"],
                    p=0.5
                )
            )

        # 6. 随机遮挡（可以在PIL或Tensor上操作，这里自定义类支持两种）
        occlusion_config = aug_config.get("random_occlusion", {})
        if occlusion_config.get("enable", False):
            train_transforms.append(
                RandomOcclusion(
                    max_blocks=occlusion_config.get("max_blocks", 3),
                    block_size_min=occlusion_config.get("block_size_min", 0.05),
                    block_size_max=occlusion_config.get("block_size_max", 0.25),
                    p=0.5
                )
            )

        # 7. 归一化（最后一步）
        train_transforms.append(
            transforms.Normalize(mean=config.normalize_mean, std=config.normalize_std)
        )

        return transforms.Compose(train_transforms)
    else:
        # 验证集：只使用基础变换
        return transforms.Compose(base_transforms)


def create_data_loaders(data_dir, batch_size, train_ratio=0.8, random_seed=42):
    """
    创建训练集和验证集的数据加载器
    Args:
        data_dir: 数据根目录
        batch_size: 批次大小
        train_ratio: 训练集比例
        random_seed: 随机种子
    Returns:
        train_loader: 训练集数据加载器
        val_loader: 验证集数据加载器
        train_dataset: 训练数据集对象
        val_dataset: 验证数据集对象
    """
    # 设置随机种子，保证可复现
    torch.manual_seed(random_seed)
    random.seed(random_seed)

    # 获取数据变换
    train_transform = get_data_transforms(is_train=True)
    val_transform = get_data_transforms(is_train=False)

    # 创建完整数据集（先不应用变换，后续划分后分别应用）
    full_dataset = LicensePlateDataset(
        data_dir=data_dir,
        class_names=config.class_names,
        transform=None  # 后面单独处理
    )

    # 计算训练集和验证集大小
    total_size = len(full_dataset)
    train_size = int(total_size * train_ratio)
    val_size = total_size - train_size

    # 随机划分数据集
    train_indices, val_indices = random_split(
        range(total_size),
        [train_size, val_size],
        generator=torch.Generator().manual_seed(random_seed)
    )

    # 自定义Subset类，允许分别应用不同的transform
    class SubsetWithTransform(Dataset):
        def __init__(self, dataset, indices, transform):
            self.dataset = dataset
            self.indices = list(indices)
            self.transform = transform

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, idx):
            original_idx = self.indices[idx]
            image_path = self.dataset.image_paths[original_idx]
            label = self.dataset.labels[original_idx]

            # 读取图片
            try:
                image = Image.open(image_path).convert('RGB')
            except Exception as e:
                print(f"无法读取图片 {image_path}: {e}")
                image = Image.new('RGB', (config.img_width, config.img_height), (0, 0, 0))

            # 应用对应的transform
            if self.transform:
                image = self.transform(image)

            return image, label

    # 创建训练和验证数据集（分别应用不同的transform）
    train_dataset = SubsetWithTransform(full_dataset, train_indices, train_transform)
    val_dataset = SubsetWithTransform(full_dataset, val_indices, val_transform)

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # 训练集打乱
        num_workers=0,  # Windows下建议设为0，避免多进程问题
        pin_memory=True if torch.cuda.is_available() else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # 验证集不打乱
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )

    print(f"\n数据集划分完成:")
    print(f"  训练集: {len(train_dataset)} 张图片")
    print(f"  验证集: {len(val_dataset)} 张图片")
    print(f"  批大小: {batch_size}")
    print(f"  训练批次数: {len(train_loader)}")
    print(f"  验证批次数: {len(val_loader)}")

    return train_loader, val_loader, train_dataset, val_dataset


def get_single_image_transform():
    """
    获取单张预测图片的变换
    与验证集保持一致，但不包含数据增强
    Returns:
        transform: 图像变换
    """
    return transforms.Compose([
        transforms.Resize((config.img_height, config.img_width)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.normalize_mean, std=config.normalize_std)
    ])


if __name__ == "__main__":
    # 测试代码
    print("测试数据加载模块...")

    # 测试数据增强
    print("\n1. 测试数据增强变换:")
    train_transform = get_data_transforms(is_train=True)
    val_transform = get_data_transforms(is_train=False)
    print(f"   训练集变换:\n{train_transform}")
    print(f"\n   验证集变换:\n{val_transform}")

    # 测试随机遮挡
    print("\n2. 测试随机遮挡类:")
    occlusion = RandomOcclusion(max_blocks=2, block_size_min=0.1, block_size_max=0.2, p=1.0)
    print(f"   创建随机遮挡增强: {occlusion}")

    # 测试随机噪声
    print("\n3. 测试随机噪声类:")
    noise = RandomGaussianNoise(mean=0.0, std=0.05, p=1.0)
    print(f"   创建随机噪声增强: {noise}")

    print("\n数据加载模块测试完成！")
