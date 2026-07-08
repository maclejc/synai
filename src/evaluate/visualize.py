"""模型对比可视化模块。

本模块用于生成四种关键图表，对比 Baseline / Multi-Modal / Baseline+BBB / Multi-Modal+BBB
四个模型在 α-突触核蛋白聚集抑制任务上的表现：

- ROC 曲线：横轴假阳率(FPR)、纵轴真阳率(TPR)，衡量整体判别能力，AUC=0.5 为随机水平。
- PR 曲线：横轴召回率(Recall)、纵轴精确率(Precision)，在类别不平衡时比 ROC 更敏感；
  随机基线为正例占比 baseline_precision = y_true.mean()（即全预测为正时的精确率）。
- 富集因子(Enrichment Factor, EF)曲线：衡量在排序队列前 x% 中活性化合物相对随机的富集倍数，
  EF=1 表示与随机筛选相当，EF>1 表示模型在前端有富集能力，是虚拟筛选的关键指标。
- 指标柱状图：直观对比各模型的 AUROC / AUPRC / EF@1%。
"""
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from pathlib import Path
import sys
# 将项目根目录加入搜索路径，便于直接以脚本方式运行本文件
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.models.baseline import MGATGraphSAGEBaseline
from src.models.multimodal import MultiModalASynPredictor
from src.models.bbb_gat import BBBPredictor
from src.data.dataset import MolecularDataset
from src.utils.paths import resolve
from torch_geometric.loader import DataLoader
import yaml
def load_config(config_path=str(resolve("configs", "config.yaml"))):
    """加载 YAML 配置文件。

    参数:
        config_path: 配置文件路径，默认为 configs/config.yaml。
    返回:
        解析后的配置字典。
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)
def get_predictions(model, loader, device, is_multimodal=False):
    """在给定数据集上推理，收集模型预测分数与真实标签。

    参数:
        model: 已加载权重的模型实例。
        loader: PyG 数据加载器。
        device: 推理设备(cpu/cuda)。
        is_multimodal: 是否为多模态模型；多模态模型 forward 返回 (pred, attn)，需解包。

    返回:
        (preds, labels): 预测分数数组与真实标签数组，形状均为 (n_samples,)。
    """
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            if is_multimodal:
                # 多模态模型返回 (预测, 注意力权重)，这里仅取预测部分
                pred, _ = model(batch)
            else:
                pred = model(batch)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    return np.array(all_preds), np.array(all_labels)
def plot_roc_pr_comparison(results_dict, output_dir=str(resolve("results", "figures"))):
    """绘制 ROC 与 PR 曲线对比图(并排双子图)。

    - ROC 曲线反映在不同阈值下真阳率(TPR)随假阳率(FPR)的变化，对类别平衡与不平衡均适用，
      对角线 y=x 为随机分类器基线(AUC=0.5)。
    - PR 曲线反映精确率(Precision)随召回率(Recall)的变化，在正例稀少(类别不平衡)时更敏感；
      随机基线为正例在样本中的占比 y_true.mean()，因为随机预测时精确率期望等于正例比例。

    参数:
        results_dict: {模型名: {"y_true": 标签数组, "y_score": 预测分数数组}}。
        output_dir: 图片输出目录。
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    # 各模型固定配色，保证多张图中同一模型颜色一致
    colors = {
        "Baseline": "#4C72B0",
        "Multi-Modal": "#DD8452",
        "Baseline+BBB": "#55A467",
        "Multi-Modal+BBB": "#C44E52"
    }
    # ---- 左子图：ROC 曲线 ----
    for name, res in results_dict.items():
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_score"])
        roc_auc = auc(fpr, tpr)
        color = colors.get(name, "#8C8C8C")
        axes[0].plot(fpr, tpr, color=color, lw=2.5, label=f"{name} (AUC={roc_auc:.3f})")
    # 随机分类器基线：AUC=0.5
    axes[0].plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.4, label="Random")
    axes[0].set_xlabel("False Positive Rate", fontsize=12)
    axes[0].set_ylabel("True Positive Rate", fontsize=12)
    axes[0].set_title("ROC Curve Comparison", fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10, loc="lower right")
    axes[0].grid(alpha=0.3, linestyle='--')
    # ---- 右子图：PR 曲线 ----
    for name, res in results_dict.items():
        precision, recall, _ = precision_recall_curve(res["y_true"], res["y_score"])
        ap = average_precision_score(res["y_true"], res["y_score"])
        color = colors.get(name, "#8C8C8C")
        axes[1].plot(recall, precision, color=color, lw=2.5, label=f"{name} (AP={ap:.3f})")
    # PR 曲线的随机基线：随机分类器的精确率期望等于正例占比
    # （即把所有样本都判为正时的 precision = 正例数/总数 = y_true.mean()）
    baseline_precision = res["y_true"].mean()
    axes[1].axhline(y=baseline_precision, color='k', linestyle='--', lw=1.5, alpha=0.4, label=f"Random (AP={baseline_precision:.3f})")
    axes[1].set_xlabel("Recall", fontsize=12)
    axes[1].set_ylabel("Precision", fontsize=12)
    axes[1].set_title("Precision-Recall Curve Comparison", fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10, loc="lower left")
    axes[1].grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    # 同时保存 PDF(用于论文) 和 PNG(用于快速查看)
    plt.savefig(f"{output_dir}/roc_pr_comparison.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/roc_pr_comparison.png", dpi=300, bbox_inches='tight')
    print(f"✓ ROC/PR comparison saved to {output_dir}/roc_pr_comparison.pdf")
    plt.close()
def plot_enrichment_factors(results_dict, fractions=[0.01, 0.05, 0.10, 0.15, 0.20], output_dir=str(resolve("results", "figures"))):
    """绘制富集因子(Enrichment Factor, EF)曲线。

    EF 衡量模型排序能力：按预测分数从高到低取前 frac 比例样本，
    其中活性化合物的命中率相对随机命中的倍数。EF=1 表示与随机筛选相当，
    EF>1 表示模型在前端有富集能力——这是虚拟筛选场景下最关心的指标，
    因为药物筛选通常只对排名最靠前的少量分子进行实验验证。

    参数:
        results_dict: {模型名: {"y_true": 标签数组, "y_score": 预测分数数组}}。
        fractions: 计算 EF 时取顶部前 x 比例(如 1%、5%)。
        output_dir: 图片输出目录。
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    colors = {
        "Baseline": "#4C72B0",
        "Multi-Modal": "#DD8452",
        "Baseline+BBB": "#55A467",
        "Multi-Modal+BBB": "#C44E52"
    }
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, res in results_dict.items():
        y_true = res["y_true"]
        y_score = res["y_score"]
        ef_values = []
        for frac in fractions:
            n = len(y_true)
            # 至少取 1 个样本，避免数据量过小时 top_n 为 0
            top_n = max(1, int(n * frac))
            # 按预测分数降序排序，取前 top_n 个样本的索引
            sorted_idx = np.argsort(y_score)[::-1]
            top_hits = y_true[sorted_idx[:top_n]].sum()
            total_hits = y_true.sum()
            # 随机情况下，前 frac 比例样本中期望命中的活性化合物数
            random_hits = total_hits * frac
            # EF = 实际命中 / 随机命中；random_hits=0 时无法计算，置 0
            ef = top_hits / random_hits if random_hits > 0 else 0.0
            ef_values.append(ef)
        color = colors.get(name, "#8C8C8C")
        ax.plot([f * 100 for f in fractions], ef_values, marker='o', color=color, lw=2.5, markersize=8, label=name)
    # EF=1 为随机基线
    ax.axhline(y=1.0, color='k', linestyle='--', lw=1.5, alpha=0.4, label="Random (EF=1.0)")
    ax.set_xlabel("Top % of Ranked Compounds", fontsize=12)
    ax.set_ylabel("Enrichment Factor", fontsize=12)
    ax.set_title("Enrichment Factor Curves", fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/enrichment_factors.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/enrichment_factors.png", dpi=300, bbox_inches='tight')
    print(f"✓ Enrichment factor curves saved to {output_dir}/enrichment_factors.pdf")
    plt.close()
def plot_metrics_barplot(metrics_dict, output_dir=str(resolve("results", "figures"))):
    """绘制三个核心指标的柱状对比图(AUROC / AUPRC / EF@1%)。

    用于直观横向对比各模型在三个维度上的表现差异：
    - AUROC 衡量整体判别能力；
    - AUPRC 在不平衡数据下更关注正例；
    - EF@1% 关注顶部 1% 的富集能力(虚拟筛选场景最关心)。
    纵轴起止范围手动收紧以放大差异(否则差异在 0-1 全量程下不明显)。

    参数:
        metrics_dict: {模型名: {"AUROC":..., "AUPRC":..., "EF@1%":...}}。
        output_dir: 图片输出目录。
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    models = list(metrics_dict.keys())
    aurocs = [metrics_dict[m]["AUROC"] for m in models]
    auprcs = [metrics_dict[m]["AUPRC"] for m in models]
    ef1s = [metrics_dict[m]["EF@1%"] for m in models]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = ["#4C72B0", "#DD8452", "#55A467", "#C44E52"]
    # ---- 子图 1：AUROC ----
    axes[0].bar(range(len(models)), aurocs, color=colors[:len(models)], edgecolor='black', linewidth=1.5)
    axes[0].set_xticks(range(len(models)))
    axes[0].set_xticklabels(models, rotation=15, ha='right', fontsize=10)
    axes[0].set_ylabel("AUROC", fontsize=12)
    axes[0].set_title("AUROC Comparison", fontsize=13, fontweight='bold')
    # 收紧 y 轴范围以放大模型间差异
    axes[0].set_ylim([0.80, 0.95])
    axes[0].grid(axis='y', alpha=0.3, linestyle='--')
    # 在柱顶标注数值
    for i, v in enumerate(aurocs):
        axes[0].text(i, v + 0.005, f"{v:.3f}", ha='center', fontsize=10, fontweight='bold')
    # ---- 子图 2：AUPRC ----
    axes[1].bar(range(len(models)), auprcs, color=colors[:len(models)], edgecolor='black', linewidth=1.5)
    axes[1].set_xticks(range(len(models)))
    axes[1].set_xticklabels(models, rotation=15, ha='right', fontsize=10)
    axes[1].set_ylabel("AUPRC", fontsize=12)
    axes[1].set_title("AUPRC Comparison", fontsize=13, fontweight='bold')
    axes[1].set_ylim([0.85, 0.95])
    axes[1].grid(axis='y', alpha=0.3, linestyle='--')
    for i, v in enumerate(auprcs):
        axes[1].text(i, v + 0.005, f"{v:.3f}", ha='center', fontsize=10, fontweight='bold')
    # ---- 子图 3：EF@1% ----
    axes[2].bar(range(len(models)), ef1s, color=colors[:len(models)], edgecolor='black', linewidth=1.5)
    axes[2].set_xticks(range(len(models)))
    axes[2].set_xticklabels(models, rotation=15, ha='right', fontsize=10)
    axes[2].set_ylabel("EF@1%", fontsize=12)
    axes[2].set_title("EF@1% Comparison", fontsize=13, fontweight='bold')
    # EF=1 为随机基线，用红色虚线标出
    axes[2].axhline(y=1.0, color='red', linestyle='--', lw=1.5, alpha=0.5, label="Random")
    axes[2].grid(axis='y', alpha=0.3, linestyle='--')
    axes[2].legend(fontsize=9)
    for i, v in enumerate(ef1s):
        axes[2].text(i, v + 0.05, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/metrics_barplot.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/metrics_barplot.png", dpi=300, bbox_inches='tight')
    print(f"✓ Metrics bar plot saved to {output_dir}/metrics_barplot.pdf")
    plt.close()


def _load_compatible_checkpoint(model, prefixes, device):
    """按前缀查找兼容的 checkpoint 并加载到 model 中。

    遍历所有匹配的 checkpoint（按文件修改时间从新到旧），逐个尝试加载到 model。
    返回首个成功加载的 checkpoint 路径；全部不兼容时返回 None。

    不同训练轮次或 PyG 版本升级可能产生架构不兼容的旧 checkpoint（如 GATConv 的
    lin → lin_src/lin_dst 变更）。此函数自动跳过不兼容的，选用最新兼容的那个。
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
    """主流程：依次加载四个模型权重，推理测试集，生成全部对比图表。

    对比的四个模型依次为：
      1) Baseline          —— 仅图神经网络(MGAT+GraphSAGE)
      2) Multi-Modal       —— 融合蛋白序列/构象/物化三模态
      3) Baseline+BBB      —— 与 BBB(血脑屏障)预测联合训练的 Baseline
      4) Multi-Modal+BBB   —— 与 BBB 联合训练的多模态模型
    每个模型加载 checkpoint 后调用 get_predictions 收集预测，再统一绘图。
    """
    print("=" * 60)
    print("Generating Visualizations for Model Comparison")
    print("=" * 60)
    config = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_dataset = MolecularDataset(
        str(resolve("data", "processed", "asyn_agg_test.csv")),
        smiles_column="canonical_smiles",
        label_column="active"
    )
    # shuffle=False 保证预测顺序与数据集一致，便于后续按顺序分析
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)
    print(f"\nTest dataset size: {len(test_dataset)}")
    from src.evaluate.metrics import evaluate_all
    results_dict = {}
    metrics_dict = {}

    # --- [1/4] Baseline ---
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
        results_dict["Baseline"] = {"y_true": labels, "y_score": preds}
        metrics = evaluate_all(labels, preds)
        metrics_dict["Baseline"] = metrics
        print(f"  AUROC: {metrics['AUROC']:.4f}, AUPRC: {metrics['AUPRC']:.4f}")
    else:
        print("  ⚠ Skipped: no compatible checkpoint found")

    # --- [2/4] Multi-Modal ---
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
        preds, labels = get_predictions(multimodal_model, test_loader, device, is_multimodal=True)
        results_dict["Multi-Modal"] = {"y_true": labels, "y_score": preds}
        metrics = evaluate_all(labels, preds)
        metrics_dict["Multi-Modal"] = metrics
        print(f"  AUROC: {metrics['AUROC']:.4f}, AUPRC: {metrics['AUPRC']:.4f}")
    else:
        print("  ⚠ Skipped: no compatible checkpoint found")

    # --- [3/4] Baseline+BBB ---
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
        preds, labels = get_predictions(baseline_bbb_model, test_loader, device, is_multimodal=False)
        results_dict["Baseline+BBB"] = {"y_true": labels, "y_score": preds}
        metrics = evaluate_all(labels, preds)
        metrics_dict["Baseline+BBB"] = metrics
        print(f"  AUROC: {metrics['AUROC']:.4f}, AUPRC: {metrics['AUPRC']:.4f}")
    else:
        print("  ⚠ Skipped: no compatible checkpoint found (run train_joint_bbb.py first)")

    # --- [4/4] Multi-Modal+BBB ---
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
        preds, labels = get_predictions(multimodal_bbb_model, test_loader, device, is_multimodal=True)
        results_dict["Multi-Modal+BBB"] = {"y_true": labels, "y_score": preds}
        metrics = evaluate_all(labels, preds)
        metrics_dict["Multi-Modal+BBB"] = metrics
        print(f"  AUROC: {metrics['AUROC']:.4f}, AUPRC: {metrics['AUPRC']:.4f}")
    else:
        print("  ⚠ Skipped: no compatible checkpoint found (run train_joint_bbb.py --use_multimodal first)")

    if not results_dict:
        print("\n✗ No models loaded. Please train models first.")
        return
    print("\n" + "=" * 60)
    print("Generating Figures")
    print("=" * 60)
    # 所有模型推理完毕后，统一调用三个绘图函数
    plot_roc_pr_comparison(results_dict)
    plot_enrichment_factors(results_dict)
    plot_metrics_barplot(metrics_dict)
    print("\n✓ All visualizations generated successfully!")
    print("  Figures saved in: results/figures/")
if __name__ == "__main__":
    main()
