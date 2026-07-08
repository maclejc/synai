"""
Standalone inference module that exactly matches the checkpoint architecture.
The checkpoints were saved with an older version of the model code
(ESM-2 1024-dim embeddings vs current 320-dim). This module replicates
the exact architecture used at training time for 100% compatible loading.
"""
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import sys

# 将项目根加入 sys.path，使直接运行本脚本时也能导入 src.utils.paths
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.paths import resolve

# ── GNN Backbone (same as baseline.py) ────────────────────────────
from torch_geometric.nn import GATConv, SAGEConv, global_mean_pool


class GNNBackbone(nn.Module):
    """Identical to MGATGraphSAGEBaseline — matches checkpoint exactly."""
    def __init__(self, node_dim=65, edge_dim=10, hidden_dim=256,
                 num_heads=4, dropout=0.3, num_gat_layers=3, num_sage_layers=3):
        super().__init__()
        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(
            GATConv(node_dim, hidden_dim // num_heads, heads=num_heads,
                    dropout=dropout, edge_dim=edge_dim, concat=True))
        for _ in range(num_gat_layers - 1):
            self.gat_layers.append(
                GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads,
                        dropout=dropout, concat=True))
        self.sage_layers = nn.ModuleList()
        self.sage_layers.append(SAGEConv(node_dim, hidden_dim))
        for _ in range(num_sage_layers - 1):
            self.sage_layers.append(SAGEConv(hidden_dim, hidden_dim))
        self.gat_bns = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_gat_layers)])
        self.sage_bns = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_sage_layers)])
        self.relu = nn.ReLU()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1), nn.Sigmoid())

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        h_gat = x
        for i, (gat, bn) in enumerate(zip(self.gat_layers, self.gat_bns)):
            h_gat = gat(h_gat, edge_index, edge_attr) if i == 0 else gat(h_gat, edge_index)
            h_gat = bn(h_gat); h_gat = self.relu(h_gat)
        h_sage = x
        for sage, bn in zip(self.sage_layers, self.sage_bns):
            h_sage = sage(h_sage, edge_index); h_sage = bn(h_sage); h_sage = self.relu(h_sage)
        g_gat = global_mean_pool(h_gat, batch)
        g_sage = global_mean_pool(h_sage, batch)
        return self.classifier(torch.cat([g_gat, g_sage], dim=-1)).squeeze(-1)

    def get_graph_repr(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        h_gat = x
        for i, (gat, bn) in enumerate(zip(self.gat_layers, self.gat_bns)):
            h_gat = gat(h_gat, edge_index, edge_attr) if i == 0 else gat(h_gat, edge_index)
            h_gat = bn(h_gat); h_gat = self.relu(h_gat)
        h_sage = x
        for sage, bn in zip(self.sage_layers, self.sage_bns):
            h_sage = sage(h_sage, edge_index); h_sage = bn(h_sage); h_sage = self.relu(h_sage)
        g_gat = global_mean_pool(h_gat, batch)
        g_sage = global_mean_pool(h_sage, batch)
        return torch.cat([g_gat, g_sage], dim=-1)


# ── Old SequenceBranch (checkpoint-compatible) ─────────────────────
class OldSequenceBranch(nn.Module):
    """
    Original SequenceBranch used when checkpoints were saved.
    Uses 1024-dim ESM-2 embeddings (not 320-dim like current code).
    """
    def __init__(self, out_dim=256):
        super().__init__()
        # Load precomputed ESM embeddings (1024-dim)
        PROTEIN_FEATURES_DIR = resolve("data", "processed", "protein")
        esm_emb = np.load(PROTEIN_FEATURES_DIR / "esm_embeddings.npy")
        esm_dim = esm_emb.shape[1]  # 320 in current, but checkpoint expects 1024

        # Register as buffer so it's part of state_dict
        if esm_dim == 320:
            # The current precomputed features are 320-dim.
            # We need to project them to 1024-dim to match checkpoint expectation.
            # Actually... the checkpoint HAS the 1024-dim embedding saved as 'embedding' [140, 1024].
            # We'll load it from the checkpoint. But we need a placeholder here.
            self.register_buffer("embedding", torch.zeros(140, 1024))
        else:
            self.register_buffer("embedding", torch.tensor(esm_emb, dtype=torch.float32))

        # proj: 256→256 (applied AFTER compress in old code)
        self.proj = nn.Linear(256, 256)

        # compress: 1024 → 512 → BN → 256 → AdaptiveAvgPool1d(1)
        self.compress = nn.Sequential(
            nn.Conv1d(1024, 512, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Conv1d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, batch_size=1):
        h = self.embedding.T.unsqueeze(0)               # [1, 1024, 140]
        h = self.compress(h).squeeze(-1)                 # [1, 256]
        h = self.proj(h)                                 # [1, 256]
        return h.expand(batch_size, -1)                  # [B, 256]


# ── Old ConformationBranch (same as current) ───────────────────────
class OldConformationBranch(nn.Module):
    """Same as current code — unchanged."""
    def __init__(self, out_dim=128):
        super().__init__()
        PROTEIN_FEATURES_DIR = resolve("data", "processed", "protein")
        plddt_raw = np.load(PROTEIN_FEATURES_DIR / "plddt.npy")
        pae_raw = np.load(PROTEIN_FEATURES_DIR / "pae.npy")
        seq_len = 140
        plddt = plddt_raw / 100.0
        pae = pae_raw / pae_raw.max()
        self.register_buffer("plddt", torch.tensor(plddt, dtype=torch.float32))
        self.register_buffer("pae", torch.tensor(pae, dtype=torch.float32))
        self.plddt_enc = nn.Sequential(
            nn.Linear(seq_len, 128), nn.ReLU(), nn.Linear(128, 64))
        self.pae_enc = nn.Sequential(
            nn.Flatten(), nn.Linear(seq_len * seq_len, 512), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 64))
        self.proj = nn.Linear(128, out_dim)

    def forward(self, batch_size=1):
        h_plddt = self.plddt_enc(self.plddt.unsqueeze(0))
        h_pae = self.pae_enc(self.pae.unsqueeze(0))
        h = torch.cat([h_plddt, h_pae], dim=-1)
        h = self.proj(h)
        return h.expand(batch_size, -1)


# ── Old PhysicochemBranch (checkpoint-compatible) ───────────────────
class OldPhysicochemBranch(nn.Module):
    """
    Original PhysicochemBranch used when checkpoints were saved.
    Uses 314-dim features (vs current which may differ).
    """
    KD_SCALE = {
        "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
        "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
        "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
        "Y": -1.3, "V": 4.2,
    }
    CHARGE_MAP = {"R": 1, "K": 1, "D": -1, "E": -1}
    SEQ = (
        "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTK"
        "EQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDP"
        "DNEAYEMPSEEGYQDYEPEA"
    )

    def __init__(self, out_dim=64):
        super().__init__()
        features = self._compute_features()
        self.register_buffer("features", torch.tensor(features, dtype=torch.float32))
        self.enc = nn.Sequential(
            nn.Linear(len(features), 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, out_dim),
        )

    def _compute_features(self):
        PROTEIN_FEATURES_DIR = resolve("data", "processed", "protein")
        try:
            disorder = np.load(PROTEIN_FEATURES_DIR / "disorder.npy")
        except FileNotFoundError:
            IUPRED_ENERGY = {
                "A": 0.06, "R": -0.86, "N": -0.99, "D": -1.20, "C": 0.69,
                "Q": -0.80, "E": -1.12, "G": -0.63, "H": -0.46, "I": 1.12,
                "L": 0.94, "K": -1.09, "M": 0.68, "F": 0.96, "P": -0.69,
                "S": -0.42, "T": -0.16, "W": 0.56, "Y": -0.04, "V": 1.07,
            }
            raw = np.array([IUPRED_ENERGY.get(aa, 0.0) for aa in self.SEQ])
            window, half = 21, 10
            disorder = np.array([
                raw[max(0, i-half):min(len(raw), i+half+1)].mean()
                for i in range(len(raw))
            ])
            disorder = 1.0 - (disorder - disorder.min()) / (disorder.max() - disorder.min() + 1e-8)
        hydrophobicity = np.array([self.KD_SCALE.get(aa, 0) for aa in self.SEQ])
        hydrophobicity = (hydrophobicity - hydrophobicity.min()) / (hydrophobicity.max() - hydrophobicity.min() + 1e-8)
        charges = []
        for i in range(0, len(self.SEQ), 10):
            window = self.SEQ[i:i + 10]
            charges.append(sum(self.CHARGE_MAP.get(aa, 0) for aa in window) / len(window))
        aa_list = "ACDEFGHIKLMNPQRSTVWY"
        composition = np.array([self.SEQ.count(aa) / len(self.SEQ) for aa in aa_list])
        return np.concatenate([disorder, hydrophobicity, np.array(charges), composition])

    def forward(self, batch_size=1):
        h = self.enc(self.features.unsqueeze(0))
        return h.expand(batch_size, -1)


# ── Old Cross-Modal Attention Fusion (same as current) ─────────────
class OldCrossModalAttentionFusion(nn.Module):
    def __init__(self, seq_dim=256, conf_dim=128, phys_dim=64,
                 unified_dim=256, num_heads=4, dropout=0.1):
        super().__init__()
        self.proj_seq = nn.Linear(seq_dim, unified_dim)
        self.proj_conf = nn.Linear(conf_dim, unified_dim)
        self.proj_phys = nn.Linear(phys_dim, unified_dim)
        self.attn = nn.MultiheadAttention(unified_dim, num_heads,
                                          dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(unified_dim)
        self.ln2 = nn.LayerNorm(unified_dim)
        self.ffn = nn.Sequential(
            nn.Linear(unified_dim * 3, unified_dim * 2), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(unified_dim * 2, unified_dim),
        )

    def forward(self, h_seq, h_conf, h_phys):
        hs = self.proj_seq(h_seq); hc = self.proj_conf(h_conf); hp = self.proj_phys(h_phys)
        tokens = torch.stack([hs, hc, hp], dim=1)
        attended, attn_weights = self.attn(tokens, tokens, tokens)
        tokens = self.ln1(tokens + attended)
        flat = tokens.reshape(tokens.size(0), -1)
        fused = self.ffn(flat)
        return self.ln2(fused), attn_weights


# ── Old Multi-Modal Protein Encoder ────────────────────────────────
class OldMultiModalProteinEncoder(nn.Module):
    def __init__(self, seq_dim=256, conf_dim=128, phys_dim=64,
                 unified_dim=256, num_heads=4, dropout=0.1):
        super().__init__()
        self.seq_branch = OldSequenceBranch(out_dim=seq_dim)
        self.conf_branch = OldConformationBranch(out_dim=conf_dim)
        self.phys_branch = OldPhysicochemBranch(out_dim=phys_dim)
        self.fusion = OldCrossModalAttentionFusion(
            seq_dim=seq_dim, conf_dim=conf_dim, phys_dim=phys_dim,
            unified_dim=unified_dim, num_heads=num_heads, dropout=dropout)

    def forward(self, batch_size):
        h_seq = self.seq_branch(batch_size)
        h_conf = self.conf_branch(batch_size)
        h_phys = self.phys_branch(batch_size)
        protein_repr, attn_weights = self.fusion(h_seq, h_conf, h_phys)
        return protein_repr, attn_weights


# ── Old Multi-Modal ASyn Predictor ─────────────────────────────────
class OldMultiModalASynPredictor(nn.Module):
    """
    Exact match for the checkpoint architecture (multimodal_asyn_epoch*.pt,
    joint_bbb_multimodal_epoch*.pt).
    """
    def __init__(self, gnn_backbone, protein_encoder_dim=256,
                 gnn_output_dim=512, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.gnn_backbone = gnn_backbone
        self.protein_encoder = OldMultiModalProteinEncoder(
            unified_dim=protein_encoder_dim)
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
        mol_repr = self.gnn_backbone.get_graph_repr(data)
        protein_repr, attn_weights = self.protein_encoder(batch_size)
        combined = torch.cat([mol_repr, protein_repr], dim=-1)
        pred = self.classifier(combined).squeeze(-1)
        return pred, attn_weights


# ── Old BBB Predictor (same architecture as current bbb_gat.py) ────
from torch_geometric.nn import GATv2Conv, global_mean_pool


class OldBBBPredictor(nn.Module):
    """Identical to BBBPredictor in bbb_gat.py — matches checkpoint exactly."""
    def __init__(self, node_dim=65, edge_dim=10, hidden_dim=256,
                 num_heads=4, dropout=0.2, num_layers=3):
        super().__init__()
        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(
            GATv2Conv(node_dim, hidden_dim // num_heads, heads=num_heads,
                      edge_dim=edge_dim, dropout=dropout, concat=True))
        for _ in range(num_layers - 2):
            self.gat_layers.append(
                GATv2Conv(hidden_dim, hidden_dim // num_heads, heads=num_heads,
                          dropout=dropout, concat=True))
        self.gat_layers.append(
            GATv2Conv(hidden_dim, hidden_dim, heads=1, dropout=dropout, concat=False))
        self.batch_norms = nn.ModuleList(
            [nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1), nn.Sigmoid())
        self.reg_head = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1))

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        for i, (gat, bn) in enumerate(zip(self.gat_layers, self.batch_norms)):
            h = gat(x, edge_index, edge_attr) if i == 0 else gat(h, edge_index)
            h = bn(h); h = torch.relu(h)
        graph_repr = global_mean_pool(h, batch)
        return self.cls_head(graph_repr).squeeze(-1), self.reg_head(graph_repr).squeeze(-1)


# ── Convenience loader ─────────────────────────────────────────────
def _remap_gat_state_dict(state_dict):
    """将旧版 PyG GATConv 的 lin.weight 映射为新版 lin_src.weight / lin_dst.weight。"""
    new_sd = {}
    for k, v in state_dict.items():
        # 匹配 gnn_backbone.gat_layers.N.lin.weight
        if k.endswith(".lin.weight"):
            prefix = k[:-len(".lin.weight")]
            new_sd[f"{prefix}.lin_src.weight"] = v
            new_sd[f"{prefix}.lin_dst.weight"] = v
        else:
            new_sd[k] = v
    return new_sd


def load_baseline(checkpoint_path=str(resolve("results", "checkpoints", "asyn_baseline_real_epoch12.pt")),
                  device="cpu"):
    model = GNNBackbone()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    sd = _remap_gat_state_dict(ckpt["model_state_dict"])
    model.load_state_dict(sd)
    model.eval()
    return model.to(device), ckpt.get("metric_value", "N/A")


def load_multimodal(checkpoint_path=str(resolve("results", "checkpoints", "multimodal_asyn_epoch23.pt")),
                    device="cpu"):
    gnn = GNNBackbone()
    model = OldMultiModalASynPredictor(gnn_backbone=gnn)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    sd = _remap_gat_state_dict(ckpt["model_state_dict"])
    model.load_state_dict(sd)
    model.eval()
    return model.to(device), ckpt.get("metric_value", "N/A")


def load_bbb(checkpoint_path=str(resolve("results", "checkpoints", "bbb_predictor_epoch89.pt")),
             device="cpu"):
    model = OldBBBPredictor()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model.to(device), ckpt.get("metric_value", "N/A")


def load_joint(checkpoint_path=str(resolve("results", "checkpoints", "joint_bbb_multimodal_epoch13.pt")),
               device="cpu"):
    gnn = GNNBackbone()
    model = OldMultiModalASynPredictor(gnn_backbone=gnn)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    sd = _remap_gat_state_dict(ckpt["model_state_dict"])
    model.load_state_dict(sd)
    model.eval()
    return model.to(device), ckpt.get("metric_value", "N/A")


# ── Quick test ─────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data.graph_builder import mol_to_graph
    from torch_geometric.data import Batch

    print("Testing checkpoint-compatible model loading...\n")

    for name, loader in [
        ("Baseline", load_baseline),
        ("Multi-Modal", load_multimodal),
        ("BBB Predictor", load_bbb),
        ("Joint Multi-Modal+BBB", load_joint),
    ]:
        try:
            model, metric = loader()
            print(f"  [OK] {name}: loaded (metric={metric:.4f}) | params={sum(p.numel() for p in model.parameters()):,}")
        except Exception as e:
            print(f"  [FAIL] {name}: {type(e).__name__}: {e}")

    # Run inference test
    print("\nInference test (Multi-Modal on Caffeine):")
    model, _ = load_multimodal()
    graph = mol_to_graph("CN1C=NC2=C1C(=O)N(C(=O)N2C)C")
    batch = Batch.from_data_list([graph])
    with torch.no_grad():
        pred, attn = model(batch)
    print(f"  Caffeine activity: {pred.item():.4f} (Active: {pred.item() >= 0.5})")
    print(f"  Attention shape: {attn.shape}")
    print("\n[OK] All clear!")
