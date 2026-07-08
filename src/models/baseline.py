"""M-GAT-GraphSAGE 基线模型。

文件用途：
    定义 M-GAT-GraphSAGE 基线模型，用于图分类任务的对比实验。

架构设计理念：
    采用 GAT（图注意力网络）与 SAGE（GraphSAGE）双分支并行融合架构。
    - GAT 分支：通过注意力机制学习邻居的重要性权重，并能利用边特征增强
      消息传递的表达能力，适合捕捉结构化的关系信息。
    - SAGE 分支：基于邻居均值聚合，具有稳定的归纳学习能力，对节点特征
      的统计分布变化较为鲁棒，与 GAT 的注意力机制形成互补。
    两条分支独立提取图表示后在特征维度拼接，再经 MLP 分类器输出预测概率，
    从而融合“注意力加权聚合”与“均值聚合”两种视角的信息。
"""
import torch
import torch.nn as nn
from torch_geometric.nn import GATConv, SAGEConv, global_mean_pool, global_max_pool
from typing import Optional
class MGATGraphSAGEBaseline(nn.Module):
    """M-GAT-GraphSAGE 基线模型（GAT + SAGE 双分支融合）。

    设计动机：
        双分支（GAT + SAGE）融合旨在结合两种聚合策略的优势：
        - GAT 通过可学习的注意力权重自适应地衡量邻居贡献，并能融合边特征，
          擅长刻画细粒度的关系结构。
        - SAGE 采用固定的均值聚合，计算高效且归纳性强，对注意力学习可能
          引入的噪声具有互补的稳定作用。
        二者并行编码后拼接，使模型同时获得“加权”与“均匀”两种图表示，
        提升特征表达的鲁棒性与泛化能力。

    GAT 分支边特征的使用：
        第一层 GAT 使用 edge_dim 以在输入阶段注入原始边特征，帮助注意力
        机制在低层建立对关系的建模；后续层不再传入 edge_attr，原因是
        原始边特征已在前层被编码进节点隐表示中，且深层重复使用原始边特征
        可能引入噪声并增加计算开销。

    SAGE 分支的作用：
        作为 GAT 的互补分支，仅依赖节点特征与图拓扑进行均值聚合，提供
        不受注意力权重影响的稳定表示，缓解 GAT 注意力可能过度聚焦的风险。

    多头注意力 concat=True：
        将每个头输出的 hidden_dim//num_heads 维向量在特征维拼接，拼接后
        总维度恢复为 hidden_dim，使每个头关注不同的子空间，并保持输出
        维度一致以便后续 BN 处理。

    全局均值池化：
        将图中所有节点的表示取均值，得到固定维度的图级表示，使模型能够
        处理变大小的图并输出图级预测。
    """
    def __init__(
        self,
        node_dim: int = 65,
        edge_dim: int = 10,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.3,
        num_gat_layers: int = 3,
        num_sage_layers: int = 3
    ):
        """初始化双分支融合模型。

        参数:
            node_dim: 节点特征维度。
            edge_dim: 边特征维度（仅 GAT 第一层使用）。
            hidden_dim: 隐藏层维度，多头拼接后保持该维度。
            num_heads: GAT 注意力头数。
            dropout: Dropout 比率，作用于注意力与分类器。
            num_gat_layers: GAT 分支层数。
            num_sage_layers: SAGE 分支层数。
        """
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.dropout = dropout
        # GAT 分支：第一层使用 edge_dim 注入原始边特征，建立底层关系建模
        self.gat_layers = nn.ModuleList()
        # 输入层：接收原始节点特征，并通过 edge_dim 融合边特征
        self.gat_layers.append(
            GATConv(
                node_dim,
                hidden_dim // num_heads,  # 每头维度，拼接后恢复为 hidden_dim
                heads=num_heads,
                dropout=dropout,
                edge_dim=edge_dim,  # 仅第一层使用边特征
                concat=True
            )
        )
        # 中间隐藏层：不再传入 edge_dim，避免重复引入原始边特征造成噪声
        for _ in range(num_gat_layers - 2):
            self.gat_layers.append(
                GATConv(
                    hidden_dim,
                    hidden_dim // num_heads,
                    heads=num_heads,
                    dropout=dropout,
                    concat=True
                )
            )
        # 最后一层 GAT：输出节点级 GAT 表示
        self.gat_layers.append(
            GATConv(
                hidden_dim,
                hidden_dim // num_heads,
                heads=num_heads,
                dropout=dropout,
                concat=True
            )
        )
        # SAGE 分支：仅使用节点特征与拓扑进行均值聚合，作为 GAT 的互补
        self.sage_layers = nn.ModuleList()
        self.sage_layers.append(SAGEConv(node_dim, hidden_dim))
        for _ in range(num_sage_layers - 1):
            self.sage_layers.append(SAGEConv(hidden_dim, hidden_dim))
        # 每层后接 BN，稳定训练并加速收敛
        self.gat_bns = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_gat_layers)])
        self.sage_bns = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_sage_layers)])
        self.relu = nn.ReLU()
        # 融合维度 = GAT 与 SAGE 两分支图表示拼接后的总维度
        fusion_dim = hidden_dim * 2
        # MLP 分类器：输出单一概率值（Sigmoid 用于二分类）
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, data):
        """前向传播：双分支编码 → 全局池化 → 特征融合 → 分类。

        参数:
            data: PyG Batch 数据，包含 x（节点特征）、edge_index（边拓扑）、
                  edge_attr（边特征）、batch（节点到图的归属索引）。

        返回:
            out: 每个图的预测概率向量，形状为 [num_graphs]。

        流程:
            1. GAT 分支逐层编码节点表示（第一层融合边特征）。
            2. SAGE 分支并行编码节点表示。
            3. 两分支分别做全局均值池化得到图级表示。
            4. 在特征维拼接后送入 MLP 分类器输出概率。
        """
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        # ===== GAT 分支：注意力加权聚合 =====
        h_gat = x
        for i, (gat, bn) in enumerate(zip(self.gat_layers, self.gat_bns)):
            if i == 0:
                # 第一层传入 edge_attr，融合原始边特征
                h_gat = gat(h_gat, edge_index, edge_attr)
            else:
                # 后续层仅使用节点隐表示与拓扑，不再注入原始边特征
                h_gat = gat(h_gat, edge_index)
            h_gat = bn(h_gat)
            h_gat = self.relu(h_gat)
        # ===== SAGE 分支：均值聚合，与 GAT 互补 =====
        h_sage = x
        for sage, bn in zip(self.sage_layers, self.sage_bns):
            h_sage = sage(h_sage, edge_index)
            h_sage = bn(h_sage)
            h_sage = self.relu(h_sage)
        # 全局均值池化：将变长节点表示汇聚为固定维图级表示
        g_gat = global_mean_pool(h_gat, batch)
        g_sage = global_mean_pool(h_sage, batch)
        # 特征拼接融合两分支信息
        g_fusion = torch.cat([g_gat, g_sage], dim=-1)
        out = self.classifier(g_fusion).squeeze(-1)
        return out

    def get_graph_repr(self, data):
        """提取图级融合表示（不经过分类器），用于特征分析或下游任务。

        参数:
            data: PyG Batch 数据，与 forward 输入一致。

        返回:
            g_fusion: GAT 与 SAGE 两分支图表示拼接后的特征，形状为
                     [num_graphs, hidden_dim*2]。
        """
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        # ===== GAT 分支：注意力加权聚合 =====
        h_gat = x
        for i, (gat, bn) in enumerate(zip(self.gat_layers, self.gat_bns)):
            if i == 0:
                # 第一层传入 edge_attr，融合原始边特征
                h_gat = gat(h_gat, edge_index, edge_attr)
            else:
                # 后续层仅使用节点隐表示与拓扑，不再注入原始边特征
                h_gat = gat(h_gat, edge_index)
            # 批归一化
            h_gat = bn(h_gat)
            h_gat = self.relu(h_gat)

        # ===== SAGE 分支：均值聚合，与 GAT 互补 =====
        h_sage = x
        for sage, bn in zip(self.sage_layers, self.sage_bns):
            # 全程仅用节点特征 + 图拓扑
            h_sage = sage(h_sage, edge_index)
            # 批归一化
            h_sage = bn(h_sage)
            h_sage = self.relu(h_sage)

        # 全局均值池化：将变长节点表示汇聚为固定维图级表示
        g_gat = global_mean_pool(h_gat, batch)
        g_sage = global_mean_pool(h_sage, batch)

        # 特征拼接融合两分支信息
        g_fusion = torch.cat([g_gat, g_sage], dim=-1)
        return g_fusion

if __name__ == "__main__":
    from torch_geometric.data import Data, Batch
    print("Testing M-GAT-GraphSAGE Baseline model...")
    x = torch.randn(20, 65)
    edge_index = torch.tensor([
        [0, 1, 1, 2, 2, 3, 3, 4],
        [1, 0, 2, 1, 3, 2, 4, 3]
    ], dtype=torch.long)
    edge_attr = torch.randn(8, 10)
    data1 = Data(x=x[:10], edge_index=edge_index[:, :4], edge_attr=edge_attr[:4])
    data2 = Data(x=x[10:], edge_index=edge_index[:, 4:] - 10, edge_attr=edge_attr[4:])
    batch = Batch.from_data_list([data1, data2])
    model = MGATGraphSAGEBaseline(
        node_dim=65,
        edge_dim=10,
        hidden_dim=256,
        num_heads=4,
        dropout=0.3
    )
    out = model(batch)
    print(f"\nOutput shape: {out.shape}")
    print(f"Output values: {out}")
    repr = model.get_graph_repr(batch)
    print(f"\nGraph representation shape: {repr.shape}")
    num_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {num_params:,}")
    print("\n✓ Baseline model works correctly!")
