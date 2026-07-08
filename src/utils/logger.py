"""实验日志记录器。

以 JSONL（每行一个 JSON 对象）格式持久化每个 epoch 的训练/验证指标，
便于后续读取、比较最佳 epoch 以及与其它实验对比。JSONL 相比普通 JSON
支持流式追加写入，更适合训练过程中持续记录日志的场景。
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from .paths import resolve


class ExperimentLogger:
    def __init__(self, log_dir: str = str(resolve("results", "logs")), experiment_name: str = None):
        """初始化日志记录器。

        Args:
            log_dir: 日志存放目录，不存在时会自动创建。
            experiment_name: 实验名称，作为日志文件名前缀；
                为空时回退到 "default"，避免文件名为空。
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name or "default"
        self.log_file = self.log_dir / f"{self.experiment_name}.jsonl"

    def log(self, **kwargs: Dict[str, Any]):
        """追加写入一条日志记录。

        自动将 torch.Tensor 等带 ``item()`` 方法的对象转换为 Python 标量，
        以保证 JSON 可序列化；对 list/tuple 内的元素递归处理。

        Args:
            **kwargs: 待记录的键值对，如 epoch、val_auroc、loss 等。

        Returns:
            None
        """
        clean_kwargs = {}
        for k, v in kwargs.items():
            if hasattr(v, 'item'):
                # 单元素张量转标量，避免 JSON 序列化失败
                clean_kwargs[k] = v.item()
            elif isinstance(v, (list, tuple)):
                # 列表/元组中的张量也需逐个提取标量
                clean_kwargs[k] = [x.item() if hasattr(x, 'item') else x for x in v]
            else:
                clean_kwargs[k] = v
        record = {
            "timestamp": datetime.now().isoformat(),
            "experiment": self.experiment_name,
            **clean_kwargs
        }
        # 追加模式写入，保证多次调用不会覆盖历史记录
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def read_logs(self):
        """读取当前实验的全部日志记录。

        Returns:
            list[dict]: 每行解析为一个字典；文件不存在时返回空列表。
        """
        if not self.log_file.exists():
            return []
        logs = []
        with open(self.log_file, "r", encoding="utf-8") as f:
            for line in f:
                logs.append(json.loads(line))
        return logs

    def get_best_epoch(self, metric: str = "val_auroc", mode: str = "max"):
        """根据指定指标查询历史最佳 epoch。

        Args:
            metric: 用于比较的指标名，需与 log 时写入的键一致。
            mode: 比较方式，"max" 表示越大越好（如 AUROC），
                其它值表示越小越好（如 loss）。

        Returns:
            tuple: (best_epoch, best_metric_value)；无日志时为 (None, None)。
        """
        logs = self.read_logs()
        if not logs:
            return None, None
        if mode == "max":
            # 缺失指标按 -inf 处理，确保不会误判为最佳
            best = max(logs, key=lambda x: x.get(metric, -float('inf')))
        else:
            # 缺失指标按 +inf 处理，确保不会误判为最佳
            best = min(logs, key=lambda x: x.get(metric, float('inf')))
        return best.get("epoch"), best.get(metric)
