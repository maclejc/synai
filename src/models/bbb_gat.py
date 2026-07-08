import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool
from typing import Tuple
class BBBPredictor(nn.Module):
    """基于 3 层 GATv2Conv 的血脑屏障穿透性预测器。

    双头输出：
    - cls_head: BBB+/BBB- 分类概率（Sigmoid 输出 [0,1]）
    - reg_head: logBB 连续值回归（无激活函数，可输出任意实数）

    GATv2Conv 相比 GATConv 改进了注意力计算顺序（先线性变换再计算注意力），
    实践中表达能力更强、性能更优。预训练后通过 freeze() 冻结，作为联合优化的"BBB 裁判"。
    """
    def __init__(
        self,
        node_dim: int = 65,
        edge_dim: int = 10,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.2,
        num_layers: int = 3
    ):
        super().__init__()
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.dropout = dropout
        # === GATv2 层堆叠 ===
        # 每层输出 hidden_dim 维：中间层用多头(num_heads)拼接(concat=True)，
        # 每头维度 = hidden_dim // num_heads，拼接后总维度仍为 hidden_dim
        self.gat_layers = nn.ModuleList()
        # 第 1 层：引入边特征(化学键信息)，65 → 256
        self.gat_layers.append(
            GATv2Conv(
                node_dim,
                hidden_dim // num_heads,
                heads=num_heads,
                edge_dim=edge_dim,
                dropout=dropout,
                concat=True
            )
        )
        # 中间层：256 → 256（仅传递节点特征，不重复传入边特征）
        for _ in range(num_layers - 2):
            self.gat_layers.append(
                GATv2Conv(
                    hidden_dim,
                    hidden_dim // num_heads,
                    heads=num_heads,
                    dropout=dropout,
                    concat=True
                )
            )
        # 最后层：256 → 256（单头、不拼接，输出干净的图级特征）
        self.gat_layers.append(
            GATv2Conv(
                hidden_dim,
                hidden_dim,
                heads=1,
                dropout=dropout,
                concat=False
            )
        )
        # BatchNorm 加速收敛、稳定训练
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)
        ])
        # 分类头：BBB+/BBB- 概率
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        # 回归头：logBB 连续值（脑/血浆浓度比的对数）
        self.reg_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
    def forward(self, data) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播：分子图 → GAT 编码 → 全局池化 → 双头预测。"""
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        # 逐层消息传递：第 1 层使用边特征，后续层仅用节点特征
        for i, (gat, bn) in enumerate(zip(self.gat_layers, self.batch_norms)):
            if i == 0:
                h = gat(x, edge_index, edge_attr)
            else:
                h = gat(h, edge_index)
            h = bn(h)
            h = torch.relu(h)
        # 全局均值池化：将变长节点特征聚合为图级固定维度表示 [B, hidden_dim]
        graph_repr = global_mean_pool(h, batch)
        bbb_cls = self.cls_head(graph_repr).squeeze(-1)
        bbb_reg = self.reg_head(graph_repr).squeeze(-1)
        return bbb_cls, bbb_reg
    def freeze(self):
        """冻结所有参数（联合训练时调用，保证 BBB 预测分数稳定不漂移）。"""
        for param in self.parameters():
            param.requires_grad = False
    def unfreeze(self):
        """解冻所有参数（如需微调 BBB 预测器时调用）。"""
        for param in self.parameters():
            param.requires_grad = True
if __name__ == "__main__":
    from torch_geometric.data import Data, Batch
    print("Testing BBB Predictor...")
    x = torch.randn(20, 65)
    edge_index = torch.tensor([
        [0, 1, 1, 2, 2, 3, 3, 4],
        [1, 0, 2, 1, 3, 2, 4, 3]
    ], dtype=torch.long)
    edge_attr = torch.randn(8, 10)
    data1 = Data(x=x[:10], edge_index=edge_index[:, :4], edge_attr=edge_attr[:4])
    data2 = Data(x=x[10:], edge_index=edge_index[:, 4:] - 10, edge_attr=edge_attr[4:])
    batch = Batch.from_data_list([data1, data2])
    model = BBBPredictor(
        node_dim=65,
        edge_dim=10,
        hidden_dim=256,
        num_heads=4,
        dropout=0.2
    )
    bbb_cls, bbb_reg = model(batch)
    print(f"\nOutput shapes:")
    print(f"  Classification: {bbb_cls.shape}")
    print(f"  Regression: {bbb_reg.shape}")
    print(f"\nSample outputs:")
    print(f"  BBB+ probability: {bbb_cls[0].item():.3f}")
    print(f"  logBB value: {bbb_reg[0].item():.3f}")
    num_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {num_params:,}")
    model.freeze()
    frozen_params = sum(p.requires_grad for p in model.parameters())
    print(f"Frozen parameters: {frozen_params} (should be 0)")
    model.unfreeze()
    unfrozen_params = sum(p.requires_grad for p in model.parameters())
    print(f"Unfrozen parameters: {unfrozen_params}")
    print("\n✓ BBB Predictor works correctly!")
