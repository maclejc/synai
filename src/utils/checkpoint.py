"""模型检查点管理器。

负责训练过程中检查点的保存、加载与淘汰管理。通过 ``max_keep``
策略只保留指标最优的若干个检查点，既保证可恢复最优模型，
又避免磁盘被大量历史检查点占满。
"""
import torch
from pathlib import Path
from typing import Dict, Any, Optional
import shutil

from .paths import resolve


class CheckpointManager:
    def __init__(self, checkpoint_dir: str = str(resolve("results", "checkpoints")), max_keep: int = 3):
        """初始化检查点管理器。

        Args:
            checkpoint_dir: 检查点存放目录，不存在时自动创建。
            max_keep: 最多保留的检查点数量，超出时按指标淘汰较差者。
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_keep = max_keep
        # 维护 (metric_value, path) 列表，用于后续按指标排序淘汰
        self.checkpoints = []

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metric_value: float,
        experiment_name: str,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        **kwargs: Dict[str, Any]
    ) -> Path:
        """保存一次检查点到磁盘。

        将模型、优化器（以及可选的学习率调度器）的状态一并保存，
        以便训练中断后可从任意 epoch 完全恢复。

        Args:
            model: 待保存的模型，仅保存 state_dict 而非整个对象。
            optimizer: 优化器，保存其状态可恢复动量等中间量。
            epoch: 当前训练轮次，用于命名与后续筛选。
            metric_value: 当前 epoch 的评估指标值，作为淘汰排序依据。
            experiment_name: 实验名，用于检查点文件命名前缀。
            scheduler: 可选的学习率调度器，传入则会一同保存其状态。
            **kwargs: 额外需要持久化的字段。

        Returns:
            Path: 本次保存的检查点文件路径。
        """
        checkpoint_path = self.checkpoint_dir / f"{experiment_name}_epoch{epoch}.pt"
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metric_value": metric_value,
            **kwargs
        }
        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        torch.save(checkpoint, checkpoint_path)
        self.checkpoints.append((metric_value, checkpoint_path))
        if len(self.checkpoints) > self.max_keep:
            # 按指标降序排列，保留 top-K，其余视为较差并删除
            self.checkpoints.sort(key=lambda x: x[0], reverse=True)
            for _, old_path in self.checkpoints[self.max_keep:]:
                if old_path.exists():
                    old_path.unlink()
            self.checkpoints = self.checkpoints[:self.max_keep]
        print(f"Checkpoint saved: {checkpoint_path}")
        return checkpoint_path

    def load(
        self,
        checkpoint_path: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: str = "cpu"
    ) -> Dict[str, Any]:
        """从指定检查点恢复模型及训练状态。

        Args:
            checkpoint_path: 检查点文件路径。
            model: 待加载权重的模型。
            optimizer: 若需恢复训练则传入；仅做推理时可为 None。
            scheduler: 若需恢复学习率调度状态则传入。
            device: 加载到的目标设备，默认 CPU 以避免显存不足。

        Returns:
            Dict[str, Any]: 检查点中的全部字段，便于调用方读取额外信息。

        Raises:
            FileNotFoundError: 检查点文件不存在时抛出。
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        # map_location 保证在任意设备保存的检查点都能加载到目标设备
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        # 仅在调用方需要且检查点中存在时才恢复优化器状态
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        print(f"Checkpoint loaded: {checkpoint_path}")
        print(f"Epoch: {checkpoint.get('epoch')}, Metric: {checkpoint.get('metric_value')}")
        return checkpoint

    def get_best_checkpoint(self) -> Optional[Path]:
        """获取当前内存列表中指标最优的检查点路径。

        仅基于本次进程内 save 时记录的 ``self.checkpoints``，
        不会重新扫描磁盘。

        Returns:
            Optional[Path]: 最优检查点路径；列表为空时返回 None。
        """
        if not self.checkpoints:
            return None
        return max(self.checkpoints, key=lambda x: x[0])[1]

    def get_latest_checkpoint(self, experiment_name: str) -> Optional[Path]:
        """从磁盘扫描指定实验最近写入的检查点。

        通过文件修改时间排序，适用于进程重启后 ``self.checkpoints``
        已丢失、需要从磁盘恢复最新状态的场景。

        Args:
            experiment_name: 实验名，用于匹配文件名前缀。

        Returns:
            Optional[Path]: 最近修改的检查点路径；无匹配时返回 None。
        """
        checkpoints = sorted(
            self.checkpoint_dir.glob(f"{experiment_name}_epoch*.pt"),
            key=lambda x: x.stat().st_mtime,
            reverse=True
        )
        return checkpoints[0] if checkpoints else None
