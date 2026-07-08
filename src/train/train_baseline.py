import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
import yaml
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.models.baseline import MGATGraphSAGEBaseline
from src.losses.losses import FocalLoss
from src.data.dataset import MolecularDataset
from src.utils.seed import set_seed
from src.utils.logger import ExperimentLogger
from src.utils.checkpoint import CheckpointManager
from src.evaluate.metrics import evaluate_all, print_metrics
from src.utils.paths import resolve
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    n_batches = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch)
        loss = criterion(out, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / n_batches
def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    n_batches = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            loss = criterion(out, batch.y)
            total_loss += loss.item()
            all_preds.extend(out.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
            n_batches += 1
    import numpy as np
    metrics = evaluate_all(
        np.array(all_labels),
        np.array(all_preds)
    )
    return total_loss / n_batches, metrics
def main(args):
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    set_seed(config['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() and config['device'] == 'cuda' else 'cpu')
    print(f"Using device: {device}")
    train_dataset = MolecularDataset(
        "data/processed/asyn_agg_train.csv",
        smiles_column="canonical_smiles",
        label_column="active"
    )
    val_dataset = MolecularDataset(
        str(resolve("data", "processed", "asyn_agg_val.csv")),
        smiles_column="canonical_smiles",
        label_column="active"
    )
    test_dataset = MolecularDataset(
        "data/processed/asyn_agg_test.csv",
        smiles_column="canonical_smiles",
        label_column="active"
    )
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
    print(f"\nDataset sizes:")
    print(f"  Train: {len(train_dataset)}")
    print(f"  Val:   {len(val_dataset)}")
    print(f"  Test:  {len(test_dataset)}")
    model = MGATGraphSAGEBaseline(
        node_dim=config['graph']['node_dim'],
        edge_dim=config['graph']['edge_dim'],
        hidden_dim=config['baseline']['hidden_dim'],
        num_heads=config['baseline']['num_heads'],
        dropout=config['baseline']['dropout']
    ).to(device)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    criterion = FocalLoss(
        gamma=config['loss']['focal_gamma'],
        alpha=config['loss']['focal_alpha']
    )
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['training']['max_epochs']
    )
    logger = ExperimentLogger(experiment_name="baseline")
    checkpoint_mgr = CheckpointManager()
    best_val_auroc = 0.0
    patience_counter = 0
    print("\nStarting training...")
    for epoch in range(config['training']['max_epochs']):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_metrics = evaluate_epoch(model, val_loader, criterion, device)
        logger.log(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()}
        )
        print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val AUROC: {val_metrics['AUROC']:.4f} | Val AUPRC: {val_metrics['AUPRC']:.4f}")
        if val_metrics['AUROC'] > best_val_auroc:
            best_val_auroc = val_metrics['AUROC']
            checkpoint_mgr.save(
                model, optimizer, epoch,
                metric_value=best_val_auroc,
                experiment_name="baseline",
                scheduler=scheduler
            )
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= config['training']['early_stopping_patience']:
            print(f"\nEarly stopping at epoch {epoch}")
            break
        scheduler.step()
    print("\n" + "=" * 60)
    print("Evaluating on test set...")
    print("=" * 60)
    best_checkpoint = checkpoint_mgr.get_best_checkpoint()
    if best_checkpoint:
        checkpoint_mgr.load(best_checkpoint, model, device=device)
    _, test_metrics = evaluate_epoch(model, test_loader, criterion, device)
    print_metrics(test_metrics, "Test Set Results")
    print("\n✓ Training complete!")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(resolve("configs", "config.yaml")))
    args = parser.parse_args()
    main(args)
