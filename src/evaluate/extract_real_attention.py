import torch
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.models.multimodal import MultiModalASynPredictor
from src.models.baseline import MGATGraphSAGEBaseline
from src.data.dataset import MolecularDataset
from src.utils.paths import resolve
from torch_geometric.loader import DataLoader
import yaml
def load_config(config_path=str(resolve("configs", "config.yaml"))):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _load_compatible_checkpoint(model, prefixes, device):
    """按前缀查找兼容的 checkpoint 并加载到 model 中。

    遍历所有匹配的 checkpoint（按文件修改时间从新到旧），逐个尝试加载到 model。
    返回首个成功加载的 checkpoint 路径；全部不兼容时返回 None。
    自动跳过 PyG 版本升级导致架构不兼容的旧 checkpoint。
    """
    ckpt_dir = resolve("results", "checkpoints")
    candidates = []
    for prefix in prefixes:
        candidates.extend(ckpt_dir.glob(f"{prefix}epoch*.pt"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for ckpt_path in candidates:
        try:
            checkpoint = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            return str(ckpt_path)
        except Exception:
            continue
    return None


def extract_attention_weights():
    print("=" * 80)
    print("提取真实注意力权重")
    print("=" * 80)
    config = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    test_dataset = MolecularDataset(
        str(resolve("data", "processed", "asyn_agg_test.csv")),
        smiles_column="canonical_smiles",
        label_column="active"
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    print(f"测试集大小: {len(test_dataset)}")
    print("\n加载Multi-Modal模型...")
    gnn_backbone = MGATGraphSAGEBaseline(
        node_dim=config['graph']['node_dim'],
        edge_dim=config['graph']['edge_dim'],
        hidden_dim=config['baseline']['hidden_dim'],
        num_heads=config['baseline']['num_heads'],
        dropout=config['baseline']['dropout']
    ).to(device)
    model = MultiModalASynPredictor(
        gnn_backbone=gnn_backbone,
        protein_encoder_dim=config['multimodal']['protein_encoder_dim'],
        gnn_output_dim=config['baseline']['hidden_dim'] * 2,
        hidden_dim=config['multimodal']['hidden_dim'],
        dropout=config['multimodal']['dropout']
    ).to(device)
    ckpt_path = _load_compatible_checkpoint(model, ["multimodal_asyn_"], device)
    if not ckpt_path:
        print("✗ 未找到兼容的 Multi-Modal checkpoint，退出。")
        return None
    print(f"✓ 已加载: {Path(ckpt_path).name}")
    model.eval()
    print("✓ 模型加载成功")
    print("\n提取注意力权重...")
    all_attention_weights = []
    all_smiles = []
    all_labels = []
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            batch = batch.to(device)
            try:
                pred, attn_weights = model(batch)
                all_attention_weights.append(attn_weights.cpu().numpy())
                all_smiles.append(batch.smiles[0] if hasattr(batch, 'smiles') else f"compound_{i}")
                all_labels.append(batch.y.cpu().numpy()[0])
            except Exception as e:
                print(f"警告: 样本{i}提取失败: {e}")
                continue
    attention_data = {
        'attention_weights': np.concatenate(all_attention_weights, axis=0),
        'smiles': all_smiles,
        'labels': all_labels,
        'modality_names': ['Sequence', 'Conformation', 'Physicochemical'],
        'n_heads': 4
    }
    output_path = resolve("results", "attention_weights_real.npz")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **attention_data)
    print(f"\n✓ 注意力权重已保存到: {output_path}")
    print(f"  形状: {attention_data['attention_weights'].shape}")
    print(f"  样本数: {len(all_smiles)}")
    print(f"  头数: {attention_data['n_heads']}")
    print(f"  模态数: {len(attention_data['modality_names'])}")
    weights = attention_data['attention_weights']
    print("\n平均注意力矩阵:")
    print(f"  权重形状: {weights.shape}")
    if weights.ndim == 3:
        avg_attn = weights.mean(axis=0)
        modalities = attention_data['modality_names']
        print("\n       ", "  ".join(f"{m[:8]:>8}" for m in modalities))
        for i, query_mod in enumerate(modalities):
            row = "  ".join(f"{avg_attn[i, j]:8.3f}" for j in range(len(modalities)))
            print(f"{query_mod[:8]:>8}  {row}")
    else:
        print(f"  跳过打印（形状不符合预期）")
    print("\n" + "=" * 80)
    print("✓ 提取完成！")
    print("=" * 80)
    return attention_data
if __name__ == "__main__":
    extract_attention_weights()
