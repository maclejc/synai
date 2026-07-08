"""
多模态 α-Synuclein 聚集预测器 —— 训练脚本

训练流程：
  1. 加载配置文件与数据集（训练 / 验证 / 测试）
  2. 构建 GNN 骨干（MGAT + GraphSAGE）+ 多模态蛋白编码器
  3. 使用 Focal Loss + AdamW + CosineAnnealing 学习率调度器进行训练
  4. 基于验证集 AUROC 做 early stopping 与最优 checkpoint 保存
  5. 训练结束后在测试集上做最终评估
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader  # PyG 图数据批量加载器
import yaml
import argparse
from pathlib import Path
import sys
import numpy as np

# 将项目根目录加入 sys.path，使 src.xxx 前缀导入可用
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.models.baseline import MGATGraphSAGEBaseline
from src.models.multimodal import MultiModalASynPredictor
from src.data.dataset import MolecularDataset
from src.utils.seed import set_seed
from src.utils.logger import ExperimentLogger
from src.utils.checkpoint import CheckpointManager
from src.evaluate.metrics import evaluate_all, print_metrics
from src.losses.losses import FocalLoss
from src.utils.paths import resolve


# ============================================================================
#  单 epoch 训练
# ============================================================================

def train_epoch(model, loader, optimizer, criterion, device):
    """
    训练一个 epoch：
      - 前向传播 → 计算 Focal Loss → 反向传播 → 更新参数
      - 返回平均 batch loss
    """
    model.train()
    total_loss = 0
    n_batches = 0
    for batch in loader:
        batch = batch.to(device)          # 将当前 batch 的图数据移至 GPU/CPU
        optimizer.zero_grad()             # 清空上一轮梯度
        pred, attn_weights = model(batch) # 前向：返回预测值与跨模态注意力权重
        loss = criterion(pred, batch.y)   # 计算 Focal Loss
        loss.backward()                   # 反向传播
        optimizer.step()                  # 更新参数
        total_loss += loss.item()
        n_batches += 1
    return total_loss / n_batches         # 返回平均 loss


# ============================================================================
#  单 epoch 评估
# ============================================================================

def evaluate_epoch(model, loader, device):
    """
    在给定数据加载器上评估模型：
      - 关闭梯度计算，收集所有预测值与标签
      - 调用 evaluate_all 计算 AUROC / AUPRC / EF@1% 等指标
    """
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred, _ = model(batch)        # 前向推理，丢弃注意力权重
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    metrics = evaluate_all(
        np.array(all_labels),
        np.array(all_preds)
    )
    return metrics


# ============================================================================
#  主训练流程
# ============================================================================

def main(args):
    # ---------- 1. 加载配置 & 固定随机种子 ----------
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    set_seed(config['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() and config['device'] == 'cuda' else 'cpu')
    print(f"Using device: {device}")

    # ---------- 2. 构建数据集与 DataLoader ----------
    train_dataset = MolecularDataset(
        str(resolve("data", "processed", "asyn_agg_train.csv")),
        smiles_column="canonical_smiles",
        label_column="active"
    )
    val_dataset = MolecularDataset(
        "data/processed/asyn_agg_val.csv",
        smiles_column="canonical_smiles",
        label_column="active"
    )
    test_dataset = MolecularDataset(
        str(resolve("data", "processed", "asyn_agg_test.csv")),
        smiles_column="canonical_smiles",
        label_column="active"
    )

    # PyG DataLoader：将多个分子图拼成 batch（自动处理 node/edge 索引偏移）
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=0
    )

    # 打印数据集规模
    print(f"\nDataset sizes:")
    print(f"  Train: {len(train_dataset)}")
    print(f"  Val:   {len(val_dataset)}")
    print(f"  Test:  {len(test_dataset)}")

    # 打印训练集标签分布（正/负样本比例）
    train_dist = train_dataset.get_label_distribution()
    print(f"\nTrain Label Distribution:")
    for label, count, ratio in zip(train_dist["labels"], train_dist["counts"], train_dist["distribution"]):
        print(f"  Label {int(label)}: {count} ({ratio*100:.1f}%)")

    # ---------- 3. 构建 GNN 骨干网络 ----------
    gnn_backbone = MGATGraphSAGEBaseline(
        node_dim=config['graph']['node_dim'],
        edge_dim=config['graph']['edge_dim'],
        hidden_dim=config['baseline']['hidden_dim'],
        num_heads=config['baseline']['num_heads'],
        dropout=config['baseline']['dropout']
    ).to(device)

    # 可选：加载预训练的 GNN 骨干权重
    if args.load_backbone:
        print(f"\nLoading pretrained GNN backbone from: {args.load_backbone}")
        checkpoint = torch.load(args.load_backbone, map_location=device, weights_only=False)
        gnn_backbone.load_state_dict(checkpoint['model_state_dict'])
        print("✓ GNN backbone loaded")

    # ---------- 4. 组装多模态预测器 ----------
    model = MultiModalASynPredictor(
        gnn_backbone=gnn_backbone,
        protein_encoder_dim=config['multimodal']['protein_encoder_dim'],
        gnn_output_dim=config['baseline']['hidden_dim'] * 2,  # GAT + GraphSAGE 拼接，维度翻倍
        hidden_dim=config['multimodal']['hidden_dim'],
        dropout=config['multimodal']['dropout']
    ).to(device)

    # 打印各模块参数量
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  - GNN backbone: {sum(p.numel() for p in model.gnn_backbone.parameters()):,}")
    print(f"  - Protein encoder: {sum(p.numel() for p in model.protein_encoder.parameters()):,}")
    print(f"  - Classifier: {sum(p.numel() for p in model.classifier.parameters()):,}")

    # ---------- 5. 配置优化器 ----------
    if args.freeze_backbone:
        # 冻结 GNN 骨干：仅训练蛋白编码器 + 分类器
        print("\n⚠ Freezing GNN backbone")
        for param in model.gnn_backbone.parameters():
            param.requires_grad = False
        optimizer_params = [
            {'params': model.protein_encoder.parameters(), 'lr': config['multimodal_training']['learning_rate']},
            {'params': model.classifier.parameters(), 'lr': config['multimodal_training']['learning_rate']}
        ]
    else:
        # 端到端训练：GNN 骨干使用 0.1× 较小学习率（防止破坏预训练特征）
        print("\n✓ Training full model end-to-end")
        optimizer_params = [
            {'params': model.gnn_backbone.parameters(), 'lr': config['multimodal_training']['learning_rate'] * 0.1},
            {'params': model.protein_encoder.parameters(), 'lr': config['multimodal_training']['learning_rate']},
            {'params': model.classifier.parameters(), 'lr': config['multimodal_training']['learning_rate']}
        ]

    optimizer = optim.AdamW(
        optimizer_params,
        weight_decay=config['multimodal_training']['weight_decay']  # L2 正则化
    )

    # ---------- 6. 损失函数 & 学习率调度器 ----------
    criterion = FocalLoss(
        gamma=config['multimodal_training']['focal_gamma'],   # 聚焦参数：降低易分类样本权重
        alpha=config['multimodal_training']['focal_alpha']     # 正负样本平衡权重
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['multimodal_training']['epochs']  # 余弦退火周期 = 总 epoch 数
    )

    # ---------- 7. 日志 & Checkpoint 管理 ----------
    logger = ExperimentLogger(experiment_name="multimodal_asyn")
    checkpoint_mgr = CheckpointManager()
    best_val_auroc = 0.0
    patience_counter = 0  # early stopping 计数器

    # ---------- 8. 训练循环 ----------
    print("\nStarting training...")
    for epoch in range(config['multimodal_training']['epochs']):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate_epoch(model, val_loader, device)

        # 记录到实验日志
        logger.log(
            epoch=epoch,
            train_loss=train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()}
        )

        # 每 5 个 epoch 或前 10 个 epoch 打印一次进度
        if epoch % 5 == 0 or epoch < 10:
            print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | "
                  f"Val AUROC: {val_metrics['AUROC']:.4f} | "
                  f"Val AUPRC: {val_metrics['AUPRC']:.4f} | "
                  f"Val EF@1%: {val_metrics['EF@1%']:.2f}")

        # 若验证 AUROC 提升，保存 checkpoint 并重置 patience
        if val_metrics['AUROC'] > best_val_auroc:
            best_val_auroc = val_metrics['AUROC']
            checkpoint_mgr.save(
                model, optimizer, epoch,
                metric_value=best_val_auroc,
                experiment_name="multimodal_asyn",
                scheduler=scheduler
            )
            patience_counter = 0
            print(f"  → New best AUROC: {best_val_auroc:.4f}")
        else:
            patience_counter += 1

        # Early stopping：连续 N 个 epoch 无提升则终止
        if patience_counter >= config['multimodal_training']['early_stopping_patience']:
            print(f"\nEarly stopping at epoch {epoch}")
            break

        scheduler.step()  # 余弦退火更新学习率

    # ---------- 9. 最终评估 ----------
    print("\n" + "=" * 60)
    print("Final Evaluation on Test Set")
    print("=" * 60)

    # 加载最优 checkpoint
    best_checkpoint = checkpoint_mgr.get_best_checkpoint()
    if best_checkpoint:
        checkpoint_mgr.load(best_checkpoint, model, device=device)

    # 测试集评估
    test_metrics = evaluate_epoch(model, test_loader, device)
    print_metrics(test_metrics, "Multi-Modal Model - Test Set Results")

    # 验证集评估（最终确认）
    val_metrics = evaluate_epoch(model, val_loader, device)
    print_metrics(val_metrics, "Multi-Modal Model - Validation Set Results")

    print(f"\n✓ Training complete!")
    print(f"  Best validation AUROC: {best_val_auroc:.4f}")
    print(f"  Test AUROC: {test_metrics['AUROC']:.4f}")
    print(f"  Model saved at: {best_checkpoint}")


if __name__ == "__main__":
    # 命令行参数解析
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(resolve("configs", "config.yaml")),
                        help="配置文件路径（默认：configs/config.yaml）")
    parser.add_argument("--load_backbone", type=str, default=None,
                        help="预训练 GNN 骨干 checkpoint 路径（可选）")
    parser.add_argument("--freeze_backbone", action="store_true",
                        help="冻结 GNN 骨干参数，仅训练蛋白编码器与分类器")
    args = parser.parse_args()
    main(args)
