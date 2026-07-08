"""保存模型预测结果用于后续统计分析。

本脚本加载四个模型（Baseline / Multi-Modal / Baseline+BBB / Multi-Modal+BBB）
的检查点，在同一个测试集上生成预测分数，并保存为 pkl 与 csv 两种格式，
供 significance.py 等模块进行模型间统计比较。

关键设计说明：
    1) 所有模型使用同一个 test_loader：保证各模型预测的样本顺序与标签
       (y_true) 完全一致，否则 DeLong 检验、Bootstrap 等成对比较方法会
       因样本错位而失效（这些方法依赖“同一样本在两个模型上的配对预测”）。
       注意 DataLoader 必须设置 shuffle=False，否则顺序不可控。
    2) 同时保存 pkl 与 csv：
       - pkl 保留 Python 原生结构（嵌套 dict + numpy 数组），加载无损、
         便于脚本直接读入做统计分析；
       - csv 人类可读、便于用 Excel / pandas 快速查看与跨工具交换，
         但仅保留扁平的 y_true/y_score 两列。
"""
import torch
import numpy as np
import pandas as pd
import yaml
from pathlib import Path
import sys
import pickle
# 将项目根目录加入 sys.path，使 src.* 包可被正确导入
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.models.baseline import MGATGraphSAGEBaseline
from src.models.multimodal import MultiModalASynPredictor
from src.models.bbb_gat import BBBPredictor
from src.data.dataset import MolecularDataset
from src.utils.paths import resolve
from torch_geometric.loader import DataLoader
def load_config(config_path=str(resolve("configs", "config.yaml"))):
    """读取 YAML 配置文件。

    参数:
        config_path: 配置文件路径，默认 configs/config.yaml。

    返回:
        解析后的配置字典。
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)
def get_predictions(model, loader, device, is_multimodal=False):
    """在给定数据加载器上推理，返回预测分数与真实标签。

    参数:
        model: 已加载权重的模型（评估模式）；
        loader: DataLoader；必须 shuffle=False 以保证样本顺序稳定、可配对；
        device: 推理设备（cpu / cuda）；
        is_multimodal: 是否为多模态模型。多模态模型 forward 返回 (pred, aux)，
            需取第一项；单模态模型直接返回 pred。

    返回:
        (all_preds, all_labels): 预测分数与真实标签，均为 numpy 数组。
    """
    model.eval()
    all_preds = []
    all_labels = []
    # no_grad 关闭梯度计算，降低显存占用并加速推理
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            if is_multimodal:
                # 多模态模型返回 (预测, 辅助输出)，这里只取预测
                pred, _ = model(batch)
            else:
                pred = model(batch)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    return np.array(all_preds), np.array(all_labels)
def _load_compatible_checkpoint(model, prefixes, device):
    """按前缀查找兼容的 checkpoint 并加载到 model 中。

    遍历所有匹配的 checkpoint（按文件修改时间从新到旧），逐个尝试加载到 model。
    返回首个成功加载的 checkpoint 路径；全部不兼容时返回 None。

    不同训练轮次或 PyG 版本升级可能产生架构不兼容的旧 checkpoint（如 GATConv 的
    lin → lin_src/lin_dst 变更）。此函数自动跳过不兼容的，选用最新兼容的那个，
    使脚本对模型架构变更和多次训练叠加的场景都鲁棒。

    Args:
        model: 已实例化的模型，checkpoint 将加载到此模型。
        prefixes: 文件名前缀列表（如 ["baseline_", "asyn_baseline_real_"]），
            所有前缀的匹配结果合并后按修改时间统一排序。
        device: 推理设备。

    Returns:
        首个兼容 checkpoint 的路径字符串；无匹配或全部不兼容时返回 None。
    """
    ckpt_dir = resolve("results", "checkpoints")
    candidates = []
    for prefix in prefixes:
        candidates.extend(ckpt_dir.glob(f"{prefix}epoch*.pt"))
    if not candidates:
        return None
    # 按修改时间降序：最近训练产出的 checkpoint 优先尝试
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for ckpt_path in candidates:
        try:
            checkpoint = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            return str(ckpt_path)
        except Exception:
            # 架构不兼容（keys/shape mismatch）→ 跳过，尝试下一个
            continue
    return None


def main():
    """主流程：加载四个模型、在同一测试集上推理并保存预测结果。"""
    print("=" * 80)
    print("Saving Model Predictions for Statistical Analysis")
    print("=" * 80)
    config = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    test_dataset = MolecularDataset(
        str(resolve("data", "processed", "asyn_agg_test.csv")),
        smiles_column="canonical_smiles",
        label_column="active"
    )
    # shuffle=False 是关键：保证四个模型预测的样本顺序完全一致，
    # 从而 y_true 可直接配对用于 DeLong / Bootstrap 等成对统计检验
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)
    print(f"Test dataset size: {len(test_dataset)}")
    predictions = {}
    labels = None  # 由首个成功加载的模型填充，后续模型复用以保证 y_true 配对一致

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
        predictions["Baseline"] = {"y_score": preds, "y_true": labels}
        print(f"  ✓ Baseline predictions: {len(preds)} samples")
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
        preds, cur_labels = get_predictions(multimodal_model, test_loader, device, is_multimodal=True)
        if labels is None:
            labels = cur_labels
        predictions["Multi-Modal"] = {"y_score": preds, "y_true": labels}
        print(f"  ✓ Multi-Modal predictions: {len(preds)} samples")
    else:
        print("  ⚠ Skipped: no compatible checkpoint found")

    # --- [3/4] Baseline+BBB (联合优化) ---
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
        predictions["Baseline+BBB"] = {"y_score": preds, "y_true": labels}
        print(f"  ✓ Baseline+BBB predictions: {len(preds)} samples")
    else:
        print("  ⚠ Skipped: no compatible checkpoint found (run train_joint_bbb.py first)")

    # --- [4/4] Multi-Modal+BBB (联合优化) ---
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
        predictions["Multi-Modal+BBB"] = {"y_score": preds, "y_true": labels}
        print(f"  ✓ Multi-Modal+BBB predictions: {len(preds)} samples")
    else:
        print("  ⚠ Skipped: no compatible checkpoint found (run train_joint_bbb.py --use_multimodal first)")

    if not predictions:
        print("\n✗ No predictions generated. Please train models first.")
        return
    print("\n" + "=" * 80)
    print("Saving predictions...")
    print("=" * 80)
    output_dir = resolve("results", "predictions")
    output_dir.mkdir(parents=True, exist_ok=True)
    # pkl：保留嵌套 dict + numpy 数组结构，供 significance.py 直接加载做统计
    with open(output_dir / "all_predictions.pkl", 'wb') as f:
        pickle.dump(predictions, f)
    print(f"\n✓ Saved pickle: {output_dir / 'all_predictions.pkl'}")
    # csv：人类可读、便于跨工具查看，每个模型单独一份
    for model_name, pred_data in predictions.items():
        df = pd.DataFrame({
            'y_true': pred_data['y_true'],
            'y_score': pred_data['y_score']
        })
        # 文件名规范化：去除 + 和空格并转小写
        csv_path = output_dir / f"{model_name.replace('+', '_').replace(' ', '_').lower()}_predictions.csv"
        df.to_csv(csv_path, index=False)
        print(f"✓ Saved CSV: {csv_path}")
    print("\n" + "=" * 80)
    print("✓ All predictions saved successfully!")
    print("=" * 80)
if __name__ == "__main__":
    main()
