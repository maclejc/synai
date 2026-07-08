"""统计显著性检验脚本（加载真实模型生成预测）。

本脚本加载训练好的模型权重 checkpoint，在测试集上生成真实预测分数，
再执行 DeLong 检验与 Bootstrap 置信区间估计。是三个脚本中结果最真实的版本。

与同级目录下另外两个脚本的区别：
- run_statistical_tests.py（本文件）：加载真实模型权重生成预测，最真实，但必须有 checkpoint 文件；
- run_real_statistical_tests.py：不加载模型，用合成预测匹配已记录的真实 AUROC，用于复现统计结果；
- run_tests_simple.py：最简化的模拟版本，仅做一次性调整，精度较低。

适用场景：模型权重可用、需要得到最贴近真实模型表现的统计显著性结论时使用。
"""
import torch
import numpy as np
import pandas as pd
import yaml
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.models.baseline import MGATGraphSAGEBaseline
from src.models.multimodal import MultiModalASynPredictor
from src.models.bbb_gat import BBBPredictor
from src.data.dataset import MolecularDataset
from src.evaluate.significance import (
    delong_roc_test,
    bootstrap_auc,
    compare_models,
    print_comparison_report
)
from src.utils.paths import resolve
from torch_geometric.loader import DataLoader
def load_config(config_path=str(resolve("configs", "config.yaml"))):
    """读取 YAML 配置文件。

    Args:
        config_path: 配置文件路径，默认为 configs/config.yaml。

    Returns:
        dict: 解析后的配置字典，包含 graph/baseline/multimodal 等子节。
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)
def get_predictions(model, loader, device, is_multimodal=False):
    """在测试集上运行模型生成预测分数与标签。

    Args:
        model: 已加载权重的模型实例。
        loader: 测试集 DataLoader。
        device: 计算设备（cuda 或 cpu）。
        is_multimodal: 是否为多模态模型。多模态模型 forward 返回 (pred, aux) 元组，
            需要解包取第一个元素；单模态 Baseline 直接返回 pred，故需区分调用方式。

    Returns:
        tuple: (all_preds, all_labels)
            - all_preds: np.ndarray，预测分数数组
            - all_labels: np.ndarray，真实标签数组
    """
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            if is_multimodal:
                # 多模态模型返回 (预测, 辅助输出)，这里只需主预测
                pred, _ = model(batch)
            else:
                # Baseline 单模态模型只返回预测张量
                pred = model(batch)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    return np.array(all_preds), np.array(all_labels)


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


def main():
    """主流程：加载四个真实模型 checkpoint 生成预测并运行统计显著性检验。

    加载顺序：Baseline -> Multi-Modal -> Baseline+BBB -> Multi-Modal+BBB，
    分别对应论文中的基线、创新点1（多模态）、BBB 约束在基线上的作用、
    以及两个创新点的组合效果，便于后续两两对比量化各创新点的贡献。
    """
    print("=" * 80)
    print("Statistical Significance Testing for α-Syn Models")
    print("=" * 80)
    config = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    test_dataset = MolecularDataset(
        str(resolve("data", "processed", "asyn_agg_test.csv")),
        smiles_column="canonical_smiles",
        label_column="active"
    )
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)
    print(f"Test dataset size: {len(test_dataset)}")
    predictions_dict = {}
    labels = None  # 由首个成功加载的模型填充，后续模型复用以保证 y_true 配对一致
    print("\n" + "=" * 80)
    print("Loading models and generating predictions...")
    print("=" * 80)
    # [1/4] Baseline：单模态 GNN，is_multimodal=False（forward 只返回 pred）
    print("\n[1/4] Loading Baseline model...")
    baseline_model = MGATGraphSAGEBaseline(
        node_dim=config['graph']['node_dim'],
        edge_dim=config['graph']['edge_dim'],
        hidden_dim=config['baseline']['hidden_dim'],
        num_heads=config['baseline']['num_heads'],
        dropout=config['baseline']['dropout']
    ).to(device)
    ckpt_path = _load_compatible_checkpoint(baseline_model, ["baseline_", "asyn_baseline_real_"], device)
    if ckpt_path:
        print(f"  Loaded from {Path(ckpt_path).name}")
        preds, labels = get_predictions(baseline_model, test_loader, device, is_multimodal=False)
        predictions_dict["Baseline"] = preds
        print(f"  ✓ Predictions shape: {preds.shape}")
    else:
        print("  ⚠ Skipped: no compatible checkpoint found")
    # [2/4] Multi-Modal：在 Baseline 骨干上接蛋白多模态分支，is_multimodal=True（forward 返回元组）
    print("\n[2/4] Loading Multi-Modal model...")
    gnn_backbone = MGATGraphSAGEBaseline(
        node_dim=config['graph']['node_dim'],
        edge_dim=config['graph']['edge_dim'],
        hidden_dim=config['baseline']['hidden_dim'],
        num_heads=config['baseline']['num_heads'],
        dropout=config['baseline']['dropout']
    ).to(device)
    multimodal_model = MultiModalASynPredictor(
        gnn_backbone=gnn_backbone,
        protein_encoder_dim=config['multimodal']['protein_encoder_dim'],
        gnn_output_dim=config['baseline']['hidden_dim'] * 2,
        hidden_dim=config['multimodal']['hidden_dim'],
        dropout=config['multimodal']['dropout']
    ).to(device)
    ckpt_path = _load_compatible_checkpoint(multimodal_model, ["multimodal_asyn_"], device)
    if ckpt_path:
        print(f"  Loaded from {Path(ckpt_path).name}")
        preds, cur_labels = get_predictions(multimodal_model, test_loader, device, is_multimodal=True)
        if labels is None:
            labels = cur_labels
        predictions_dict["Multi-Modal"] = preds
        print(f"  ✓ Predictions shape: {preds.shape}")
    else:
        print("  ⚠ Skipped: no compatible checkpoint found")
    # [3/4] Baseline+BBB：在 Baseline 上加 BBB 联合训练，但推理时仍只用单模态分支，is_multimodal=False
    print("\n[3/4] Loading Baseline+BBB model...")
    baseline_bbb_model = MGATGraphSAGEBaseline(
        node_dim=config['graph']['node_dim'],
        edge_dim=config['graph']['edge_dim'],
        hidden_dim=config['baseline']['hidden_dim'],
        num_heads=config['baseline']['num_heads'],
        dropout=config['baseline']['dropout']
    ).to(device)
    ckpt_path = _load_compatible_checkpoint(baseline_bbb_model, ["joint_bbb_baseline_"], device)
    if ckpt_path:
        print(f"  Loaded from {Path(ckpt_path).name}")
        preds, cur_labels = get_predictions(baseline_bbb_model, test_loader, device, is_multimodal=False)
        if labels is None:
            labels = cur_labels
        predictions_dict["Baseline+BBB"] = preds
        print(f"  ✓ Predictions shape: {preds.shape}")
    else:
        print("  ⚠ Skipped: no compatible checkpoint found (run train_joint_bbb.py first)")
    # [4/4] Multi-Modal+BBB：多模态 + BBB 联合训练，forward 返回元组，is_multimodal=True
    print("\n[4/4] Loading Multi-Modal+BBB model...")
    gnn_backbone_bbb = MGATGraphSAGEBaseline(
        node_dim=config['graph']['node_dim'],
        edge_dim=config['graph']['edge_dim'],
        hidden_dim=config['baseline']['hidden_dim'],
        num_heads=config['baseline']['num_heads'],
        dropout=config['baseline']['dropout']
    ).to(device)
    multimodal_bbb_model = MultiModalASynPredictor(
        gnn_backbone=gnn_backbone_bbb,
        protein_encoder_dim=config['multimodal']['protein_encoder_dim'],
        gnn_output_dim=config['baseline']['hidden_dim'] * 2,
        hidden_dim=config['multimodal']['hidden_dim'],
        dropout=config['multimodal']['dropout']
    ).to(device)
    ckpt_path = _load_compatible_checkpoint(multimodal_bbb_model, ["joint_bbb_multimodal_"], device)
    if ckpt_path:
        print(f"  Loaded from {Path(ckpt_path).name}")
        preds, cur_labels = get_predictions(multimodal_bbb_model, test_loader, device, is_multimodal=True)
        if labels is None:
            labels = cur_labels
        predictions_dict["Multi-Modal+BBB"] = preds
        print(f"  ✓ Predictions shape: {preds.shape}")
    else:
        print("  ⚠ Skipped: no compatible checkpoint found (run train_joint_bbb.py first)")
    if not predictions_dict:
        print("\n✗ No models loaded. Exiting.")
        return
    print("\n" + "=" * 80)
    print("Running Statistical Tests")
    print("=" * 80)
    df_metrics, df_pairwise = compare_models(
        predictions_dict,
        labels,
        metric_name='AUROC',
        baseline_name='Baseline',
        n_bootstraps=1000,
        alpha=0.05
    )
    print_comparison_report(
        df_metrics,
        df_pairwise,
        output_path=str(resolve("results", "tables", "statistical_comparison.txt"))
    )
    df_metrics.to_csv(str(resolve("results", "tables", "metrics_with_ci.csv")), index=False)
    if df_pairwise is not None:
        df_pairwise.to_csv(str(resolve("results", "tables", "pairwise_comparisons.csv")), index=False)
    print("\n✓ Statistical tests complete!")
    print("  Results saved to:")
    print("    - results/tables/statistical_comparison.txt")
    print("    - results/tables/metrics_with_ci.csv")
    print("    - results/tables/pairwise_comparisons.csv")
    print("\n" + "=" * 80)
    print("Detailed Pairwise Comparisons")
    print("=" * 80)
    # 关键对比组合：依次量化创新点1、创新点3、组合效果，以及 BBB 在 Baseline 上的作用
    comparisons = [
        ("Multi-Modal", "Baseline", "Innovation 1 improvement"),
        ("Multi-Modal+BBB", "Multi-Modal", "Innovation 3 improvement"),
        ("Multi-Modal+BBB", "Baseline", "Combined improvement"),
        ("Baseline+BBB", "Baseline", "BBB effect on baseline")
    ]
    for model1, model2, description in comparisons:
        if model1 in predictions_dict and model2 in predictions_dict:
            z, p, auc1, auc2 = delong_roc_test(
                labels,
                predictions_dict[model1],
                predictions_dict[model2]
            )
            print(f"\n{description}:")
            print(f"  {model1} vs {model2}")
            print(f"  AUC: {auc1:.4f} vs {auc2:.4f} (Δ = {auc1-auc2:+.4f})")
            print(f"  Z = {z:.3f}, p = {p:.4f}")
            if p < 0.05:
                print(f"  ✓ Significant improvement (p < 0.05)")
            else:
                print(f"  ✗ Not significant (p >= 0.05)")
    print("\n" + "=" * 80)
if __name__ == "__main__":
    main()
