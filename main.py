# -*- coding: utf-8 -*-
"""
主入口文件
提供命令行接口，支持训练和预测两种模式
"""

import os
import argparse
import sys

# 导入其他模块
from config import config
from data_loader import create_data_loaders
from model import create_model
from train import train_model
from predict import LicensePlatePredictor, predict_single_image


def parse_args():
    """
    解析命令行参数
    Returns:
        args: 解析后的参数对象
    """
    parser = argparse.ArgumentParser(
        description='车牌分类 - 清晰/污损/遮挡 分类系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 训练模式
  python main.py --mode train --data_dir ./dataset --epochs 25

  # 预测模式
  python main.py --mode predict --model_path ./checkpoints/best_model.pth --image_path ./test.jpg

  # 查看配置
  python main.py --mode config
        '''
    )

    # 模式选择
    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['train', 'predict', 'config'],
        help='运行模式: train(训练), predict(预测), config(查看配置)'
    )

    # ==================== 训练模式参数 ====================
    parser.add_argument(
        '--data_dir',
        type=str,
        default=config.data_dir,
        help=f'数据目录 (默认: {config.data_dir})'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=config.num_epochs,
        help=f'训练轮数 (默认: {config.num_epochs})'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=config.batch_size,
        help=f'批次大小 (默认: {config.batch_size})'
    )
    parser.add_argument(
        '--lr',
        '--learning_rate',
        type=float,
        default=config.learning_rate,
        dest='learning_rate',
        help=f'学习率 (默认: {config.learning_rate})'
    )
    parser.add_argument(
        '--train_ratio',
        type=float,
        default=config.train_ratio,
        help=f'训练集比例 (默认: {config.train_ratio})'
    )
    parser.add_argument(
        '--save_dir',
        type=str,
        default=config.save_dir,
        help=f'模型保存目录 (默认: {config.save_dir})'
    )
    parser.add_argument(
        '--use_improved',
        action='store_true',
        help='是否使用改进版模型（带残差连接）'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=config.random_seed,
        help=f'随机种子 (默认: {config.random_seed})'
    )

    # ==================== 预测模式参数 ====================
    parser.add_argument(
        '--model_path',
        type=str,
        default=None,
        help='模型文件路径 (预测模式必需)'
    )
    parser.add_argument(
        '--image_path',
        type=str,
        default=None,
        help='要预测的图像路径 (预测模式必需)'
    )
    parser.add_argument(
        '--topk',
        type=int,
        default=3,
        help='返回前k个预测结果 (默认: 3)'
    )

    return parser.parse_args()


def run_train(args):
    """
    运行训练模式
    Args:
        args: 命令行参数
    """
    print("\n" + "="*60)
    print("车牌分类 - 训练模式")
    print("="*60)

    # 检查数据目录
    if not os.path.exists(args.data_dir):
        print(f"\n错误: 数据目录不存在: {args.data_dir}")
        print(f"请确保数据目录结构如下:")
        print(f"  {args.data_dir}/")
        print(f"    ├── clear/      # 清晰车牌图片")
        print(f"    ├── dirty/      # 污损车牌图片")
        print(f"    └── occluded/   # 遮挡车牌图片")
        sys.exit(1)

    # 更新配置
    config.data_dir = args.data_dir
    config.num_epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.learning_rate
    config.train_ratio = args.train_ratio
    config.save_dir = args.save_dir
    config.random_seed = args.seed

    # 打印配置
    print("\n训练配置:")
    print(f"  数据目录: {args.data_dir}")
    print(f"  训练轮数: {args.epochs}")
    print(f"  批次大小: {args.batch_size}")
    print(f"  学习率: {args.learning_rate}")
    print(f"  训练集比例: {args.train_ratio}")
    print(f"  模型保存目录: {args.save_dir}")
    print(f"  随机种子: {args.seed}")
    print(f"  使用改进版模型: {args.use_improved}")
    print(f"  设备: {config.device}")

    # 创建数据加载器
    print("\n[1/4] 加载数据...")
    train_loader, val_loader, train_dataset, val_dataset = create_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        random_seed=args.seed
    )

    # 创建模型
    print("\n[2/4] 创建模型...")
    model = create_model(
        num_classes=config.num_classes,
        use_improved=args.use_improved
    )

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  模型参数量: {total_params:,} (可训练: {trainable_params:,})")

    # 训练模型
    print("\n[3/4] 开始训练...")
    trainer = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        learning_rate=args.learning_rate,
        save_dir=args.save_dir
    )

    # 训练完成
    print("\n[4/4] 训练完成！")
    print(f"\n最佳模型已保存到: {os.path.join(args.save_dir, config.best_model_name)}")
    print(f"最佳验证准确率: {trainer.best_val_acc:.2f}%")

    # 打印训练历史
    print("\n训练历史:")
    for epoch in range(len(trainer.history['train_loss'])):
        print(
            f"  Epoch {epoch+1:2d}: "
            f"train_loss={trainer.history['train_loss'][epoch]:.4f}, "
            f"train_acc={trainer.history['train_acc'][epoch]:.2f}%, "
            f"val_loss={trainer.history['val_loss'][epoch]:.4f}, "
            f"val_acc={trainer.history['val_acc'][epoch]:.2f}%"
        )


def run_predict(args):
    """
    运行预测模式
    Args:
        args: 命令行参数
    """
    print("\n" + "="*60)
    print("车牌分类 - 预测模式")
    print("="*60)

    # 检查必需参数
    if not args.model_path:
        print("\n错误: 预测模式需要提供 --model_path 参数")
        sys.exit(1)

    if not args.image_path:
        print("\n错误: 预测模式需要提供 --image_path 参数")
        sys.exit(1)

    # 检查文件是否存在
    if not os.path.exists(args.model_path):
        print(f"\n错误: 模型文件不存在: {args.model_path}")
        sys.exit(1)

    if not os.path.exists(args.image_path):
        print(f"\n错误: 图像文件不存在: {args.image_path}")
        sys.exit(1)

    # 加载预测器
    print("\n[1/2] 加载模型...")
    predictor = LicensePlatePredictor(
        model_path=args.model_path,
        use_improved=args.use_improved
    )

    # 打印模型信息
    info = predictor.get_model_info()
    print(f"\n模型信息:")
    print(f"  类别: {info['class_names']}")
    print(f"  图像尺寸: {info['img_size']}")
    print(f"  设备: {info['device']}")
    if info.get('best_val_acc'):
        print(f"  最佳验证准确率: {info['best_val_acc']:.2f}%")
    if info.get('epoch'):
        print(f"  训练轮数: {info['epoch']}")

    # 进行预测
    print("\n[2/2] 进行预测...")
    print(f"  图像路径: {args.image_path}")

    pred_class, pred_idx, confidence, all_probs = predictor.predict(
        args.image_path,
        return_probs=True,
        topk=args.topk
    )

    # 打印预测结果
    print("\n" + "-"*40)
    print("预测结果:")
    print("-"*40)
    print(f"\n【最可能的类别】")
    print(f"  类别名称: {pred_class}")
    print(f"  类别索引: {pred_idx}")
    print(f"  置信度: {confidence:.4f} ({confidence*100:.2f}%)")

    print(f"\n【所有类别概率】")
    for i, (cls, prob) in enumerate(all_probs.items(), 1):
        bar = "█" * int(prob * 20)
        print(f"  {i}. {cls:10s} {prob:>8.2%} |{bar:<20s}|")

    # 类别说明
    print("\n" + "-"*40)
    print("类别说明:")
    print("-"*40)
    print("  clear    - 清晰车牌：车牌清晰可辨识")
    print("  dirty    - 污损车牌：车牌有污渍、磨损等")
    print("  occluded - 遮挡车牌：车牌被部分或完全遮挡")


def show_config():
    """
    显示当前配置
    """
    print("\n" + "="*60)
    print("车牌分类 - 配置信息")
    print("="*60)

    print("\n【数据配置】")
    print(f"  数据目录: {config.data_dir}")
    print(f"  图像尺寸: {config.img_height} x {config.img_width}")
    print(f"  图像通道: {config.img_channels}")
    print(f"  训练集比例: {config.train_ratio}")
    print(f"  类别: {config.class_names}")

    print("\n【数据增强配置】")
    aug = config.augment
    print(f"  随机水平翻转: {aug.get('random_horizontal_flip', 0)}")
    print(f"  随机旋转角度: {aug.get('random_rotation_degrees', 0)}")
    print(f"  颜色抖动: {aug.get('color_jitter', {})}")
    print(f"  随机噪声标准差: {aug.get('random_noise_std', 0)}")
    print(f"  随机遮挡: {aug.get('random_occlusion', {})}")

    print("\n【模型配置】")
    model_cfg = config.model
    print(f"  卷积通道数: {model_cfg.get('conv_channels', [])}")
    print(f"  卷积核大小: {model_cfg.get('kernel_size', 3)}")
    print(f"  池化窗口大小: {model_cfg.get('pool_size', 2)}")
    print(f"  全连接隐藏层: {model_cfg.get('fc_hidden_dims', [])}")
    print(f"  Dropout比率: {model_cfg.get('dropout_rate', 0.5)}")

    print("\n【训练配置】")
    print(f"  批次大小: {config.batch_size}")
    print(f"  训练轮数: {config.num_epochs}")
    print(f"  学习率: {config.learning_rate}")
    print(f"  权重衰减: {config.weight_decay}")
    print(f"  设备: {config.device}")

    print("\n【保存配置】")
    print(f"  模型保存目录: {config.save_dir}")
    print(f"  最佳模型文件名: {config.best_model_name}")
    print(f"  最后模型文件名: {config.last_model_name}")

    print("\n" + "="*60)
    print("配置说明:")
    print("="*60)
    print("""
数据目录结构要求:
  dataset/
  ├── clear/      # 清晰车牌图片
  ├── dirty/      # 污损车牌图片
  └── occluded/   # 遮挡车牌图片

训练命令示例:
  python main.py --mode train --data_dir ./dataset --epochs 25

预测命令示例:
  python main.py --mode predict --model_path ./checkpoints/best_model.pth --image_path ./test.jpg
    """)


def main():
    """
    主函数
    """
    args = parse_args()

    if args.mode == 'train':
        run_train(args)
    elif args.mode == 'predict':
        run_predict(args)
    elif args.mode == 'config':
        show_config()


if __name__ == "__main__":
    main()
