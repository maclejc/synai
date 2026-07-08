"""分子数据集与 DataLoader 创建模块。

本模块负责将 CSV 形式的分子表（含 SMILES 与标签）转换为 PyTorch Geometric
(PyG) 的 Data 对象集合，并封装为标准的 torch.utils.data.Dataset，再通过
PyG 的 DataLoader 构建批量图迭代器，供下游 GNN 训练使用。
"""
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from typing import List, Optional, Tuple
from pathlib import Path
from .graph_builder import mol_to_graph
from src.utils.paths import resolve


class MolecularDataset(Dataset):
    """分子图数据集。

    继承 torch.utils.data.Dataset 是为了与 PyG 的 DataLoader 协议兼容
    （DataLoader 依赖 __len__ / __getitem__ 接口）；但 __getitem__ 返回的
    是 PyG Data 对象而非张量，因为 PyG 的 DataLoader 会负责将多个异构大小
    的图通过拼接 + batch 向量打包成一个大图，这是普通 Tensor DataLoader 无法
    处理的。这样做可以一次性在初始化时把所有 SMILES 转为图，避免训练阶段
    重复进行 RDKit 解析，提升数据加载效率。

    Args:
        data_csv: 输入 CSV 路径，需包含 SMILES 列与可选的标签列。
        smiles_column: 存放标准化 SMILES 的列名。
        label_column: 监督学习标签列名（如 active/bbb），缺失则不附带 y。
        bbb_column: 可选的 BBB 穿透标签列名；非 None 时写入 Data.bbb 字段。
    """

    def __init__(
        self,
        data_csv: str,
        smiles_column: str = "canonical_smiles",
        label_column: str = "active",
        bbb_column: Optional[str] = None
    ):
        self.df = pd.read_csv(data_csv)
        self.smiles_column = smiles_column
        self.label_column = label_column
        self.bbb_column = bbb_column
        print(f"Building molecular graphs from {len(self.df)} compounds...")
        # 提前把整张表转成图对象缓存到内存，避免每轮训练重复解析 SMILES
        self.graphs = self._build_graphs()
        print(f"Successfully built {len(self.graphs)} graphs")

    def _build_graphs(self) -> List[Data]:
        """遍历 CSV 行，调用 mol_to_graph 构建图列表。

        Returns:
            成功转换的 PyG Data 对象列表；SMILES 非法或转换失败的样本会被跳过。
        """
        graphs = []
        for idx, row in self.df.iterrows():
            smiles = row[self.smiles_column]
            # 列名不存在时返回 None，避免 KeyError 中断整个构建过程
            label = row[self.label_column] if self.label_column in self.df.columns else None
            bbb = row[self.bbb_column] if self.bbb_column and self.bbb_column in self.df.columns else None
            graph = mol_to_graph(smiles, label=label, bbb=bbb)
            # mol_to_graph 对非法 SMILES 返回 None，跳过以保护训练流程
            if graph is not None:
                graphs.append(graph)
        return graphs

    def __len__(self) -> int:
        """返回数据集中可用图样本数量。"""
        return len(self.graphs)

    def __getitem__(self, idx: int) -> Data:
        """按索引取单个图样本。

        Args:
            idx: 样本索引。

        Returns:
            对应的 PyG Data 对象，由 PyG DataLoader 进一步批处理。
        """
        return self.graphs[idx]

    def get_label_distribution(self) -> dict:
        """统计训练集标签分布，便于检测类别不均衡问题。

        Returns:
            包含 labels/counts/distribution 三个键的字典；无标签数据返回空 dict。
        """
        # 第一个图若无 y 字段，说明整批数据未携带标签，直接返回空
        if not hasattr(self.graphs[0], "y"):
            return {}
        labels = torch.cat([g.y for g in self.graphs])
        unique, counts = torch.unique(labels, return_counts=True)
        return {
            "labels": unique.tolist(),
            "counts": counts.tolist(),
            "distribution": (counts / len(labels)).tolist()
        }

def create_dataloaders(
    train_csv: str,
    val_csv: str,
    test_csv: str,
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True,
    smiles_column: str = "canonical_smiles",
    label_column: str = "active",
    bbb_column: Optional[str] = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """为 α-Syn 聚集抑制任务构建训练/验证/测试三个 DataLoader。

    Args:
        train_csv: 训练集 CSV 路径。
        val_csv: 验证集 CSV 路径。
        test_csv: 测试集 CSV 路径。
        batch_size: 每个 batch 的图样本数。
        num_workers: 多进程数据加载工作进程数；0 表示主进程加载。
        pin_memory: 是否使用锁页内存，开启后可加速 CPU→GPU 拷贝。
        smiles_column: SMILES 列名。
        label_column: 主任务标签列名。
        bbb_column: 可选 BBB 标签列名。

    Returns:
        (train_loader, val_loader, test_loader) 三元组。训练集打乱顺序，
        验证/测试集保持顺序以便复现。
    """
    train_dataset = MolecularDataset(
        train_csv,
        smiles_column=smiles_column,
        label_column=label_column,
        bbb_column=bbb_column
    )
    val_dataset = MolecularDataset(
        val_csv,
        smiles_column=smiles_column,
        label_column=label_column,
        bbb_column=bbb_column
    )
    test_dataset = MolecularDataset(
        test_csv,
        smiles_column=smiles_column,
        label_column=label_column,
        bbb_column=bbb_column
    )
    # 训练集 shuffle=True 打破样本顺序，避免模型学到数据排列偏置
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    # 验证/测试集保持顺序，确保评估结果可复现
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    print(f"\nDataLoader Statistics:")
    print(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_dataset)} samples, {len(val_loader)} batches")
    print(f"  Test:  {len(test_dataset)} samples, {len(test_loader)} batches")
    # 打印训练集标签分布，便于提前发现类别不均衡
    train_dist = train_dataset.get_label_distribution()
    if train_dist:
        print(f"\nTrain Label Distribution:")
        for label, count, ratio in zip(train_dist["labels"], train_dist["counts"], train_dist["distribution"]):
            print(f"  Label {label}: {count} ({ratio*100:.1f}%)")
    return train_loader, val_loader, test_loader


def create_bbb_dataloaders(
    train_csv: str,
    test_csv: str,
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """为 BBB 穿透二分类任务构建训练/测试 DataLoader（无验证集）。

    Args:
        train_csv: 训练集 CSV 路径，需含 bbb 标签列。
        test_csv: 测试集 CSV 路径。
        batch_size: 每个 batch 的图样本数。
        num_workers: 多进程工作进程数。
        pin_memory: 是否使用锁页内存。

    Returns:
        (train_loader, test_loader) 二元组。
    """
    train_dataset = MolecularDataset(
        train_csv,
        smiles_column="canonical_smiles",
        label_column="bbb",
        bbb_column=None
    )
    test_dataset = MolecularDataset(
        test_csv,
        smiles_column="canonical_smiles",
        label_column="bbb",
        bbb_column=None
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    print(f"\nBBB DataLoader Statistics:")
    print(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Test: {len(test_dataset)} samples, {len(test_loader)} batches")
    return train_loader, test_loader


if __name__ == "__main__":
    # 本地自测：读取预处理后的 CSV，打印首个 batch 的张量形状以验证流水线
    print("Testing dataset creation...")
    train_csv = str(resolve("data", "processed", "asyn_agg_train.csv"))
    val_csv = str(resolve("data", "processed", "asyn_agg_val.csv"))
    test_csv = str(resolve("data", "processed", "asyn_agg_test.csv"))
    if all(Path(p).exists() for p in [train_csv, val_csv, test_csv]):
        train_loader, val_loader, test_loader = create_dataloaders(
            train_csv, val_csv, test_csv,
            batch_size=32,
            num_workers=0
        )
        for batch in train_loader:
            print(f"\nBatch shape:")
            print(f"  x: {batch.x.shape}")
            print(f"  edge_index: {batch.edge_index.shape}")
            print(f"  y: {batch.y.shape if hasattr(batch, 'y') else 'N/A'}")
            print(f"  batch: {batch.batch.shape}")
            break
    else:
        print("Data files not found. Run preprocessing first.")
