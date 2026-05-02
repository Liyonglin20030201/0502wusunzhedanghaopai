# -*- coding: utf-8 -*-
"""
训练模块
包含训练循环、验证循环、模型保存、早停策略等
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from config import config


class AverageMeter:
    """
    指标计算工具类
    用于计算和存储平均值和当前值
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """重置所有统计值"""
        self.val = 0      # 当前值
        self.avg = 0      # 平均值
        self.sum = 0      # 总和
        self.count = 0    # 计数

    def update(self, val, n=1):
        """
        更新统计值
        Args:
            val: 当前值
            n: 批量大小
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """
    计算准确率
    Args:
        output: 模型输出 (batch_size, num_classes)
        target: 真实标签 (batch_size,)
        topk: 计算top-k准确率，如 (1, 5)
    Returns:
        准确率列表，每个元素对应topk中的一个值
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        # 获取前maxk个预测结果的索引
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()

        # 比较预测结果与真实标签
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            # 计算top-k正确的数量
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


class Trainer:
    """
    训练器类
    封装训练、验证、保存模型等功能
    """

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        device=None,
        save_dir=None,
        num_epochs=None,
        learning_rate=None,
        weight_decay=None,
        class_names=None
    ):
        """
        初始化训练器
        Args:
            model: 神经网络模型
            train_loader: 训练集数据加载器
            val_loader: 验证集数据加载器
            device: 训练设备（cuda/cpu）
            save_dir: 模型保存目录
            num_epochs: 训练轮数
            learning_rate: 学习率
            weight_decay: 权重衰减
            class_names: 类别名称列表
        """
        # 使用默认配置
        self.device = device if device else config.device
        self.save_dir = save_dir if save_dir else config.save_dir
        self.num_epochs = num_epochs if num_epochs else config.num_epochs
        self.learning_rate = learning_rate if learning_rate else config.learning_rate
        self.weight_decay = weight_decay if weight_decay else config.weight_decay
        self.class_names = class_names if class_names else config.class_names

        # 模型和数据
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        # 损失函数：交叉熵损失（适合分类任务）
        self.criterion = nn.CrossEntropyLoss()

        # 优化器：Adam
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        # 学习率调度器（可选：每10个epoch衰减一次）
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=10,
            gamma=0.1
        )

        # 早停策略
        self.early_stopping_config = config.early_stopping
        self.best_val_acc = 0.0      # 最佳验证准确率
        self.best_val_loss = float('inf')  # 最佳验证损失
        self.patience_counter = 0     # 早停计数器

        # 创建保存目录
        os.makedirs(self.save_dir, exist_ok=True)

        # 训练历史记录
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

    def train_epoch(self, epoch):
        """
        训练一个epoch
        Args:
            epoch: 当前epoch编号
        Returns:
            train_loss: 训练损失
            train_acc: 训练准确率
        """
        # 将模型设置为训练模式
        self.model.train()

        # 初始化指标计算器
        losses = AverageMeter()
        top1 = AverageMeter()

        # 获取当前学习率
        current_lr = self.optimizer.param_groups[0]['lr']

        print(f"\n{'='*50}")
        print(f"Epoch {epoch + 1}/{self.num_epochs}")
        print(f"学习率: {current_lr:.6f}")
        print(f"{'='*50}")

        # 遍历训练集
        end = time.time()
        for batch_idx, (images, targets) in enumerate(self.train_loader):
            # 将数据移动到指定设备
            images = images.to(self.device)
            targets = targets.to(self.device)

            # 前向传播
            outputs = self.model(images)
            loss = self.criterion(outputs, targets)

            # 计算准确率
            acc1 = accuracy(outputs, targets, topk=(1,))[0]

            # 更新指标
            losses.update(loss.item(), images.size(0))
            top1.update(acc1[0].item(), images.size(0))

            # 反向传播和优化
            self.optimizer.zero_grad()  # 清零梯度
            loss.backward()              # 反向传播计算梯度
            self.optimizer.step()        # 更新参数

            # 打印训练信息
            if (batch_idx + 1) % config.print_freq == 0 or (batch_idx + 1) == len(self.train_loader):
                batch_time = time.time() - end
                print(
                    f"Train: [{batch_idx + 1}/{len(self.train_loader)}] "
                    f"Time: {batch_time:.2f}s "
                    f"Loss: {losses.val:.4f} ({losses.avg:.4f}) "
                    f"Acc@1: {top1.val:.2f}% ({top1.avg:.2f}%)"
                )
                end = time.time()

        # 返回这个epoch的平均损失和准确率
        return losses.avg, top1.avg

    def validate(self, epoch):
        """
        在验证集上评估模型
        Args:
            epoch: 当前epoch编号
        Returns:
            val_loss: 验证损失
            val_acc: 验证准确率
        """
        # 将模型设置为评估模式
        self.model.eval()

        # 初始化指标计算器
        losses = AverageMeter()
        top1 = AverageMeter()

        # 关闭梯度计算，节省内存和加速
        with torch.no_grad():
            for batch_idx, (images, targets) in enumerate(self.val_loader):
                # 将数据移动到指定设备
                images = images.to(self.device)
                targets = targets.to(self.device)

                # 前向传播
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)

                # 计算准确率
                acc1 = accuracy(outputs, targets, topk=(1,))[0]

                # 更新指标
                losses.update(loss.item(), images.size(0))
                top1.update(acc1[0].item(), images.size(0))

        # 打印验证结果
        print(f"\n验证集结果:")
        print(f"  损失: {losses.avg:.4f}")
        print(f"  准确率: {top1.avg:.2f}%")

        return losses.avg, top1.avg

    def _check_early_stopping(self, val_loss, val_acc):
        """
        检查是否需要早停
        Args:
            val_loss: 当前验证损失
            val_acc: 当前验证准确率
        Returns:
            should_stop: 是否应该停止训练
            is_best: 是否是最佳模型
        """
        is_best = False

        # 以准确率为主要指标
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.best_val_loss = val_loss
            self.patience_counter = 0
            is_best = True
        elif val_acc == self.best_val_acc:
            # 准确率相同时，看损失
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                is_best = True
            else:
                self.patience_counter += 1
        else:
            self.patience_counter += 1

        # 检查是否需要早停
        should_stop = False
        if self.early_stopping_config.get("enable", False):
            patience = self.early_stopping_config.get("patience", 5)
            if self.patience_counter >= patience:
                should_stop = True
                print(f"\n早停触发：连续 {patience} 个epoch没有提升")

        return should_stop, is_best

    def _save_checkpoint(self, epoch, is_best):
        """
        保存模型检查点
        Args:
            epoch: 当前epoch
            is_best: 是否是最佳模型
        """
        # 构建检查点信息
        checkpoint = {
            'epoch': epoch + 1,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'best_val_loss': self.best_val_loss,
            'config': {
                'img_height': config.img_height,
                'img_width': config.img_width,
                'img_channels': config.img_channels,
                'class_names': self.class_names,
                'normalize_mean': config.normalize_mean,
                'normalize_std': config.normalize_std
            }
        }

        # 保存最新的模型
        last_model_path = os.path.join(self.save_dir, config.last_model_name)
        torch.save(checkpoint, last_model_path)

        # 如果是最佳模型，另外保存一份
        if is_best:
            best_model_path = os.path.join(self.save_dir, config.best_model_name)
            # 复制而不是移动，这样last_model始终是最新的
            torch.save(checkpoint, best_model_path)
            print(f"  已保存最佳模型到: {best_model_path}")

    def train(self):
        """
        完整训练流程
        Returns:
            history: 训练历史记录
        """
        print(f"\n开始训练...")
        print(f"训练设备: {self.device}")
        print(f"训练轮数: {self.num_epochs}")
        print(f"类别: {self.class_names}")

        # 记录开始时间
        total_start_time = time.time()

        # 训练循环
        for epoch in range(self.num_epochs):
            # 训练一个epoch
            train_loss, train_acc = self.train_epoch(epoch)

            # 在验证集上评估
            val_loss, val_acc = self.validate(epoch)

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            # 检查早停并保存模型
            should_stop, is_best = self._check_early_stopping(val_loss, val_acc)

            # 打印epoch总结
            print(f"\nEpoch {epoch + 1} 总结:")
            print(f"  训练 - 损失: {train_loss:.4f}, 准确率: {train_acc:.2f}%")
            print(f"  验证 - 损失: {val_loss:.4f}, 准确率: {val_acc:.2f}%")
            if is_best:
                print(f"  【新最佳模型】验证准确率提升至 {val_acc:.2f}%")

            # 保存模型
            self._save_checkpoint(epoch, is_best)

            # 更新学习率
            self.scheduler.step()

            # 检查是否需要早停
            if should_stop:
                print(f"\n训练因早停策略提前结束！")
                break

        # 训练完成
        total_time = time.time() - total_start_time
        print(f"\n{'='*50}")
        print("训练完成！")
        print(f"总耗时: {total_time/60:.2f} 分钟")
        print(f"最佳验证准确率: {self.best_val_acc:.2f}%")
        print(f"{'='*50}")

        return self.history


def train_model(model, train_loader, val_loader, **kwargs):
    """
    训练模型的便捷函数
    Args:
        model: 模型实例
        train_loader: 训练集数据加载器
        val_loader: 验证集数据加载器
        **kwargs: 其他传递给Trainer的参数
    Returns:
        trainer: 训练器实例（包含训练历史）
    """
    trainer = Trainer(model, train_loader, val_loader, **kwargs)
    history = trainer.train()
    return trainer


if __name__ == "__main__":
    # 测试代码
    print("测试训练模块...")

    # 导入必要的模块
    import torch
    from model import create_model
    from data_loader import create_data_loaders

    # 检查是否有测试数据
    test_data_dir = "./dataset"
    if not os.path.exists(test_data_dir):
        print(f"\n测试数据目录不存在: {test_data_dir}")
        print("跳过数据加载测试，仅测试训练器初始化...")

        # 创建一个简单的测试
        model = create_model(num_classes=3)

        # 创建模拟数据加载器
        from torch.utils.data import DataLoader, TensorDataset

        # 创建模拟数据
        num_samples = 100
        dummy_images = torch.randn(num_samples, 3, 128, 128)
        dummy_labels = torch.randint(0, 3, (num_samples,))

        # 创建数据集和加载器
        dataset = TensorDataset(dummy_images, dummy_labels)
        train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(dataset, batch_size=16, shuffle=False)

        # 创建训练器
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=2,  # 只测试2个epoch
            save_dir="./test_checkpoints"
        )

        print(f"\n训练器创建成功！")
        print(f"  设备: {trainer.device}")
        print(f"  优化器: {trainer.optimizer}")
        print(f"  损失函数: {trainer.criterion}")
    else:
        print("\n找到数据目录，将进行完整测试...")

    print("\n训练模块测试完成！")
