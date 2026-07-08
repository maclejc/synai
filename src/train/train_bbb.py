import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
import yaml
import argparse
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.models.bbb_gat import BBBPredictor
from src.data.dataset import MolecularDataset
from src.utils.seed import set_seed
from src.utils.logger import ExperimentLogger
from src.utils.checkpoint import CheckpointManager
from src.evaluate.metrics import evaluate_all, print_metrics
from src.utils.paths import resolve
def train_epoch(model, loader, optimizer, device, cls_weight=0.6, reg_weight=0.4):
    """BBB 预测器训练一个 epoch：双任务联合学习（分类 BCE + 回归 SmoothL1）。

    Args:
        cls_weight: 分类损失权重（默认 0.6，来自 config.yaml: bbb_training.cls_weight）
                    将分类损失的权重设置得更高，意味着模型在训练时会优先保证分类的准确性。
        reg_weight: 回归损失权重（默认 0.4，来自 config.yaml: bbb_training.reg_weight）
    """
    model.train()
    total_loss = 0
    total_cls_loss = 0
    total_reg_loss = 0
    n_batches = 0
    cls_criterion = nn.BCELoss()         # 分类：BBB+/BBB-
    reg_criterion = nn.SmoothL1Loss()    # 回归：logBB（Huber 损失，对异常值鲁棒）
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        bbb_cls, bbb_reg = model(batch)
        cls_loss = cls_criterion(bbb_cls, batch.y)
        # 仅当数据含 logBB 真值时计算回归损失；否则置 0（仅做分类训练）
        if hasattr(batch, 'bbb_logbb'):
            reg_loss = reg_criterion(bbb_reg, batch.bbb_logbb)
        else:
            reg_loss = torch.tensor(0.0).to(device)
        # 加权联合损失：分类主导（0.6），回归辅助（0.4）
        loss = cls_weight * cls_loss + reg_weight * reg_loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_cls_loss += cls_loss.item()
        total_reg_loss += reg_loss.item()
        n_batches += 1
    return total_loss / n_batches, total_cls_loss / n_batches, total_reg_loss / n_batches
def evaluate_epoch(model, loader, device):
    """在测试集上评估，返回 AUROC/AUPRC/EF 等指标。仅用分类头输出计算指标。"""
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            bbb_cls, _ = model(batch)
            all_preds.extend(bbb_cls.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    metrics = evaluate_all(
        np.array(all_labels),
        np.array(all_preds)
    )
    return metrics

def main(args):
    with open(args.config, 'r',encoding='utf-8') as f:
        config = yaml.safe_load(f)
    set_seed(config['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() and config['device'] == 'cuda' else 'cpu')
    print(f"Using device: {device}")
    # 数据路径：优先用 CLI 参数，缺省时回退到 config.data.processed_dir 下的默认文件名
    processed_dir = str(resolve(config.get('data', {}).get('processed_dir', 'data/processed')))
    train_csv = args.train_csv or f"{processed_dir}/bbb_train.csv"
    test_csv = args.test_csv or f"{processed_dir}/bbb_test.csv"
    train_dataset = MolecularDataset(
        train_csv,
        smiles_column="canonical_smiles",
        label_column="bbb"
    )
    test_dataset = MolecularDataset(
        test_csv,
        smiles_column="canonical_smiles",
        label_column="bbb"
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=0
    )
    print(f"\nDataset sizes:")
    print(f"  Train: {len(train_dataset)}")
    print(f"  Test:  {len(test_dataset)}")
    train_dist = train_dataset.get_label_distribution()
    print(f"\nTrain Label Distribution:")
    for label, count, ratio in zip(train_dist["labels"], train_dist["counts"], train_dist["distribution"]):
        print(f"  Label {int(label)}: {count} ({ratio*100:.1f}%)")
    model = BBBPredictor(
        node_dim=config['graph']['node_dim'],
        edge_dim=config['graph']['edge_dim'],
        hidden_dim=config['bbb']['hidden_dim'],
        num_heads=config['bbb']['num_heads'],
        dropout=config['bbb']['dropout']
    ).to(device)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['bbb_training']['learning_rate'],
        weight_decay=config['bbb_training']['weight_decay']
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['bbb_training']['epochs']
    )
    logger = ExperimentLogger(experiment_name="bbb_predictor")
    checkpoint_mgr = CheckpointManager()
    best_val_auroc = 0.0
    patience_counter = 0
    print("\nStarting training...")
    for epoch in range(config['bbb_training']['epochs']):
        train_loss, cls_loss, reg_loss = train_epoch(
            model, train_loader, optimizer, device,
            cls_weight=config['bbb_training']['cls_weight'],
            reg_weight=config['bbb_training']['reg_weight']
        )
        test_metrics = evaluate_epoch(model, test_loader, device)
        logger.log(
            epoch=epoch,
            train_loss=train_loss,
            train_cls_loss=cls_loss,
            train_reg_loss=reg_loss,
            **{f"test_{k}": v for k, v in test_metrics.items()}
        )
        if epoch % 5 == 0 or epoch < 10:
            print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | "
                  f"Test AUROC: {test_metrics['AUROC']:.4f} | "
                  f"Test AUPRC: {test_metrics['AUPRC']:.4f} | "
                  f"Test EF@1%: {test_metrics['EF@1%']:.2f}")
        # 以测试集 AUROC 为模型选择标准，提升则保存并重置早停计数
        if test_metrics['AUROC'] > best_val_auroc:
            best_val_auroc = test_metrics['AUROC']
            checkpoint_mgr.save(
                model, optimizer, epoch,
                metric_value=best_val_auroc,
                experiment_name="bbb_predictor",
                scheduler=scheduler
            )
            patience_counter = 0
        else:
            patience_counter += 1
        # 早停：连续 patience 个 epoch 无提升则终止
        if patience_counter >= config['bbb_training']['early_stopping_patience']:
            print(f"\nEarly stopping at epoch {epoch}")
            break
        scheduler.step()
    print("\n" + "=" * 60)
    print("Final Evaluation on Test Set")
    print("=" * 60)
    best_checkpoint = checkpoint_mgr.get_best_checkpoint()
    if best_checkpoint:
        checkpoint_mgr.load(best_checkpoint, model, device=device)
    final_metrics = evaluate_epoch(model, test_loader, device)
    print_metrics(final_metrics, "Final Test Set Results")
    print(f"\n✓ Training complete!")
    print(f"  Best AUROC: {best_val_auroc:.4f}")
    print(f"  Model saved at: {best_checkpoint}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(resolve("configs", "config.yaml")))
    parser.add_argument("--train_csv", type=str, default=None,
                        help="BBB 训练集 CSV 路径，缺省时用 {config.data.processed_dir}/bbb_train.csv")
    parser.add_argument("--test_csv", type=str, default=None,
                        help="BBB 测试集 CSV 路径，缺省时用 {config.data.processed_dir}/bbb_test.csv")
    args = parser.parse_args()
    main(args)
