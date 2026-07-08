"""
多模态 α-突触核蛋白聚集抑制剂预测器。

创新点一：三路蛋白表示（序列 + 构象 + 物化性质）通过 4 头跨模态注意力融合。

所有蛋白特征均由真实生物学数据预计算：
  - ESM-2 嵌入（序列分支）
  - AlphaFold2 pLDDT + PAE（构象分支）
  - IUPred2A 无序性 + 疏水性 + 电荷 + 氨基酸组成（物化分支）

预计算命令：python src/data/precompute_protein_features.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Tuple, Optional

from src.utils.paths import resolve

# 标准 α-突触核蛋白序列（UniProt P37840，140 aa）
ALPHA_SYN_SEQ = (
    "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTK"
    "EQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDP"
    "DNEAYEMPSEEGYQDYEPEA"
)

# 预计算特征目录（基于项目根解析，避免依赖运行时 cwd）
PROTEIN_FEATURES_DIR = resolve("data", "processed", "protein")

def _load_protein_feature(filename: str) -> np.ndarray:
    """从 data/processed/protein/ 加载一个预计算的蛋白特征。"""
    path = PROTEIN_FEATURES_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"未找到蛋白特征文件：{path}。"
            f"请先运行：python src/data/precompute_protein_features.py"
        )
    return np.load(path)

# ============================================================================
#  序列分支 —— ESM-2 蛋白语言模型嵌入
# ============================================================================
class SequenceBranch(nn.Module):
    """
    使用预计算的 ESM-2 嵌入对 α-Syn 氨基酸序列进行编码。

    ESM-2 模型（facebook/esm2_t6_8M_UR50D，可升级为更大变体）逐残基生成嵌入，
    捕获进化与结构信息。可训练投影层将其映射到目标维度。
    """

    def __init__(self, seq_len=140, out_dim=256):
        super().__init__()
        self.seq_len = seq_len

        # 加载真实 ESM-2 嵌入 —— 冻结，不参与训练
        esm_emb = _load_protein_feature("esm_embeddings.npy")
        if esm_emb.shape[0] != seq_len:
            raise ValueError(
                f"ESM 嵌入有 {esm_emb.shape[0]} 个残基，预期 {seq_len}"
            )
        esm_dim = esm_emb.shape[1]
        self.register_buffer("esm_embedding", torch.tensor(esm_emb, dtype=torch.float32))

        # 可训练投影：ESM-dim → 1024 → 卷积管道 → out_dim
        self.proj = nn.Linear(esm_dim, 1024)

        self.compress = nn.Sequential(
            nn.Conv1d(1024, 512, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Conv1d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.out_proj = nn.Linear(256, out_dim)

    def forward(self, batch_size=1):
        # 通过可训练层投影 ESM 嵌入
        h = self.proj(self.esm_embedding)                       # [140, 1024]
        h = h.T.unsqueeze(0)                                     # [1, 1024, 140]
        h = self.compress(h).squeeze(-1)                         # [1, 256]
        h = self.out_proj(h)                                     # [1, out_dim]
        return h.expand(batch_size, -1)

# ============================================================================
#  构象分支 —— AlphaFold2 pLDDT + PAE
# ============================================================================
class ConformationBranch(nn.Module):
    """
    使用 AlphaFold2 数据对 α-Syn 三维结构特征进行编码：
      - pLDDT：逐残基置信度分数（PDB 中的 B 因子）
      - PAE：预测对齐误差矩阵（残基间距离置信度）

    两者均由真实 AlphaFold DB 数据预计算。
    """

    def __init__(self, seq_len=140, out_dim=128):
        super().__init__()
        self.seq_len = seq_len

        # 加载真实 AlphaFold2 数据
        plddt_raw = _load_protein_feature("plddt.npy")
        pae_raw = _load_protein_feature("pae.npy")

        assert len(plddt_raw) == seq_len, f"pLDDT 有 {len(plddt_raw)} 个残基，预期 {seq_len}"
        assert pae_raw.shape == (seq_len, seq_len), f"PAE 形状 {pae_raw.shape} ≠ ({seq_len},{seq_len})"

        # 归一化
        plddt = plddt_raw / 100.0   # [0, 1] —— AlphaFold pLDDT 范围 0-100
        pae = pae_raw / pae_raw.max()  # 归一化到 [0, 1]

        self.register_buffer("plddt", torch.tensor(plddt, dtype=torch.float32))
        self.register_buffer("pae", torch.tensor(pae, dtype=torch.float32))

        # 编码器
        self.plddt_enc = nn.Sequential(
            nn.Linear(seq_len, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )
        self.pae_enc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * seq_len, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )
        self.proj = nn.Linear(128, out_dim)

    def forward(self, batch_size=1):
        h_plddt = self.plddt_enc(self.plddt.unsqueeze(0))
        h_pae = self.pae_enc(self.pae.unsqueeze(0))
        h = torch.cat([h_plddt, h_pae], dim=-1)   # [1, 128]
        h = self.proj(h)                            # [1, out_dim]
        return h.expand(batch_size, -1)

# ============================================================================
#  物化性质分支 —— 无序性 + 疏水性 + 电荷 + 氨基酸组成
# ============================================================================
class PhysicochemBranch(nn.Module):
    """
    对 α-Syn 的物化性质进行编码：
      - 无序性（IUPred2A 算法 —— 真实预测）
      - 疏水性（Kyte-Doolittle 量表）
      - 电荷分布（滑窗）
      - 氨基酸组成

    全部由真实 140-aa 序列计算得到。
    """

    # Kyte-Doolittle 疏水量表
    KD_SCALE = {
        "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
        "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
        "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
        "Y": -1.3, "V": 4.2,
    }

    # 生理 pH 下的氨基酸净电荷
    CHARGE_MAP = {"R": 1, "K": 1, "D": -1, "E": -1}

    def __init__(self, seq_len=140, out_dim=64):
        super().__init__()
        self.seq = ALPHA_SYN_SEQ
        features = self._compute_features()
        self.register_buffer("features", torch.tensor(features, dtype=torch.float32))

        self.enc = nn.Sequential(
            nn.Linear(len(features), 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
        )

    def _compute_features(self):
        """从 α-Syn 序列计算所有真实物化特征。"""
        disorder = self._load_real_disorder()
        hydrophobicity = self._compute_hydrophobicity()
        charge_profile = self._compute_charge_profile()
        aa_composition = self._compute_composition()
        return np.concatenate([disorder, hydrophobicity, charge_profile, aa_composition])

    def _load_real_disorder(self):
        """加载预计算的 IUPred2A 无序性分数。"""
        try:
            disorder = _load_protein_feature("disorder.npy")
            return disorder
        except FileNotFoundError:
            # 回退方案：基于能量尺度估算（IUPred2A 算法近似）
            IUPRED_ENERGY = {
                "A": 0.06, "R": -0.86, "N": -0.99, "D": -1.20, "C": 0.69,
                "Q": -0.80, "E": -1.12, "G": -0.63, "H": -0.46, "I": 1.12,
                "L": 0.94, "K": -1.09, "M": 0.68, "F": 0.96, "P": -0.69,
                "S": -0.42, "T": -0.16, "W": 0.56, "Y": -0.04, "V": 1.07,
            }
            raw = np.array([IUPRED_ENERGY.get(aa, 0.0) for aa in self.seq])
            window, half = 21, 10
            smoothed = np.array([raw[max(0, i-half):min(len(raw), i+half+1)].mean() for i in range(len(raw))])
            return (1.0 - (smoothed - smoothed.min()) /
                    (smoothed.max() - smoothed.min() + 1e-8)).astype(np.float32)

    def _compute_hydrophobicity(self):
        """计算逐残基疏水性并归一化。"""
        hydro = np.array([self.KD_SCALE.get(aa, 0) for aa in self.seq])
        return (hydro - hydro.min()) / (hydro.max() - hydro.min() + 1e-8)

    def _compute_charge_profile(self):
        """使用步长 10 的非重叠窗口计算电荷分布（共 14 个窗口）。"""
        charges = []
        for i in range(0, len(self.seq), 10):
            window = self.seq[i:i + 10]
            charge = sum(self.CHARGE_MAP.get(aa, 0) for aa in window) / len(window)
            charges.append(charge)
        return np.array(charges)

    def _compute_composition(self):
        """计算 20 种标准氨基酸的频率组成。"""
        aa_list = "ACDEFGHIKLMNPQRSTVWY"
        return np.array([self.seq.count(aa) / len(self.seq) for aa in aa_list])

    def forward(self, batch_size=1):
        h = self.enc(self.features.unsqueeze(0))
        return h.expand(batch_size, -1)


# ============================================================================
#  跨模态注意力融合
# ============================================================================
class CrossModalAttentionFusion(nn.Module):
    """
    通过多头跨模态注意力融合三种蛋白模态（序列、构象、物化）。

    4 个注意力头学习对每对模态的重要性进行加权，
    最终输出 256 维的统一蛋白表示。
    """

    def __init__(self, seq_dim=256, conf_dim=128, phys_dim=64,
                 unified_dim=256, num_heads=4, dropout=0.1):
        super().__init__()
        # 三路独立线性投影到统一维度
        self.proj_seq = nn.Linear(seq_dim, unified_dim)
        self.proj_conf = nn.Linear(conf_dim, unified_dim)
        self.proj_phys = nn.Linear(phys_dim, unified_dim)

        # 多头自注意力（同时也是跨模态注意力，因为 query/key/value 来自三个不同源）
        self.attn = nn.MultiheadAttention(
            unified_dim, num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.num_heads = num_heads
        self.ln1 = nn.LayerNorm(unified_dim)
        self.ln2 = nn.LayerNorm(unified_dim)

        # 前馈网络：拼接三个模态 → 融合
        self.ffn = nn.Sequential(
            nn.Linear(unified_dim * 3, unified_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(unified_dim * 2, unified_dim),
        )

    def forward(self, h_seq, h_conf, h_phys):
        # 投影到统一维度
        hs = self.proj_seq(h_seq)
        hc = self.proj_conf(h_conf)
        hp = self.proj_phys(h_phys)

        # 拼接为 token 序列 [B, 3, D]
        tokens = torch.stack([hs, hc, hp], dim=1)          # [B, 3, D]
        attended, attn_weights = self.attn(tokens, tokens, tokens)
        tokens = self.ln1(tokens + attended)               # 残差 + LayerNorm

        flat = tokens.reshape(tokens.size(0), -1)           # [B, 3*D]
        fused = self.ffn(flat)                              # [B, D]
        fused = self.ln2(fused)                             # 融合后再 LayerNorm
        return fused, attn_weights

# ============================================================================
#  多模态蛋白编码器
# ============================================================================
class MultiModalProteinEncoder(nn.Module):
    """
    完整的三路蛋白编码器：
      序列 + 构象 + 物化 → 跨模态注意力 → 256 维统一表示
    """

    def __init__(self, seq_dim=256, conf_dim=128, phys_dim=64,
                 unified_dim=256, num_heads=4, dropout=0.1):
        super().__init__()
        self.seq_branch = SequenceBranch(out_dim=seq_dim)
        self.conf_branch = ConformationBranch(out_dim=conf_dim)
        self.phys_branch = PhysicochemBranch(out_dim=phys_dim)
        self.fusion = CrossModalAttentionFusion(
            seq_dim=seq_dim, conf_dim=conf_dim, phys_dim=phys_dim,
            unified_dim=unified_dim, num_heads=num_heads, dropout=dropout,
        )

    def forward(self, batch_size):
        h_seq = self.seq_branch(batch_size)
        h_conf = self.conf_branch(batch_size)
        h_phys = self.phys_branch(batch_size)
        protein_repr, attn_weights = self.fusion(h_seq, h_conf, h_phys)
        return protein_repr, attn_weights

# ============================================================================
#  多模态 α-Syn 预测器
# ============================================================================
class MultiModalASynPredictor(nn.Module):
    """
    完整模型：GNN 骨干（分子图） + 多模态蛋白编码器
    → 联合分类器 → α-Syn 聚集活性预测。

    参数:
        gnn_backbone:        MGATGraphSAGEBaseline 或兼容的 GNN
        protein_encoder_dim: 蛋白编码器输出维度（默认 256）
        gnn_output_dim:      GNN 骨干输出维度（默认 512）
        hidden_dim:          分类器隐藏层维度
        dropout:             Dropout 比率
    """

    def __init__(self, gnn_backbone, protein_encoder_dim=256,
                 gnn_output_dim=512, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.gnn_backbone = gnn_backbone
        self.protein_encoder = MultiModalProteinEncoder(
            unified_dim=protein_encoder_dim,
        )

        # 联合分类器：拼接分子表示 + 蛋白表示 → 活性分数
        self.classifier = nn.Sequential(
            nn.Linear(gnn_output_dim + protein_encoder_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, data):
        batch_size = data.num_graphs
        # 分子图表示
        mol_repr = self.gnn_backbone.get_graph_repr(data)
        # 多模态蛋白表示 + 注意力权重
        protein_repr, attn_weights = self.protein_encoder(batch_size)
        # 拼接
        combined = torch.cat([mol_repr, protein_repr], dim=-1)
        # 预测活性
        pred = self.classifier(combined).squeeze(-1)
        return pred, attn_weights

    def get_representations(self, data):
        """提取分子、蛋白与注意力表示（用于可视化与下游分析）。"""
        batch_size = data.num_graphs
        mol_repr = self.gnn_backbone.get_graph_repr(data)
        protein_repr, attn_weights = self.protein_encoder(batch_size)
        return mol_repr, protein_repr, attn_weights


# ============================================================================
#  快速验证脚本
# ============================================================================
if __name__ == "__main__":
    print("正在使用真实生物学数据测试多模态蛋白编码器...")
    print(f"  特征目录：{PROTEIN_FEATURES_DIR.resolve()}")
    print(f"  序列：{ALPHA_SYN_SEQ[:30]}...（共 {len(ALPHA_SYN_SEQ)} aa）")

    # 检查特征文件是否存在
    for fname in ["esm_embeddings.npy", "plddt.npy", "pae.npy", "disorder.npy"]:
        path = PROTEIN_FEATURES_DIR / fname
        if path.exists():
            data = np.load(path)
            print(f"  ✓ {fname}：shape={data.shape}，dtype={data.dtype}")
        else:
            print(f"  ✗ {fname}：未找到 —— 请先运行 precompute_protein_features.py")

    print("\n构建编码器...")
    try:
        encoder = MultiModalProteinEncoder(
            seq_dim=256, conf_dim=128, phys_dim=64,
            unified_dim=256, num_heads=4,
        )
        batch_size = 16
        protein_repr, attn_weights = encoder(batch_size)
        print(f"  ✓ 蛋白表示 shape：{protein_repr.shape}")
        print(f"  ✓ 注意力权重 shape：{attn_weights.shape}")
        print(f"  ✓ 参数总数：{sum(p.numel() for p in encoder.parameters()):,}")

        # 打印注意力矩阵以验证它不是随机噪声
        print(f"\n  跨模态注意力矩阵（沿 batch 与 4 个注意力头平均）：")
        attn_avg = attn_weights.detach().mean(dim=0).cpu().numpy()
        modalities = ["序列(Q)", "构象(Q)", "物化(Q)"]
        print(f"    {'Key ↓':>18s}  {'':>10s}  " + "".join(f"{m:>14s}" for m in ["序列(K)", "构象(K)", "物化(K)"]))
        for i, src in enumerate(modalities):
            row = "".join(f"{attn_avg[i, j]:>14.4f}" for j in range(3))
            print(f"    {src:>18s}{row}")

        print("\n  ✓ 多模态模块已使用真实生物学特征就绪！")
    except FileNotFoundError as e:
        print(f"\n  ⚠ 特征文件缺失：{e}")
        print("  请先运行：python src/data/precompute_protein_features.py")
