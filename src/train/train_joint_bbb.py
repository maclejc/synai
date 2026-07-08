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
from src.models.baseline import MGATGraphSAGEBaseline
from src.models.multimodal import MultiModalASynPredictor
from src.models.bbb_gat import BBBPredictor
from src.data.dataset import MolecularDataset
from src.utils.seed import set_seed
from src.utils.logger import ExperimentLogger
from src.utils.checkpoint import CheckpointManager
from src.evaluate.metrics import evaluate_all, print_metrics
from src.losses.losses import AdversarialBarrierLoss
from src.utils.paths import resolve
def train_epoch(model, bbb_model, loader, optimizer, criterion, device):
    """联合训练一个 epoch：活性模型可训练，BBB 模型冻结(eval)作为"裁判"。

    关键设计：
    - BBB 模型始终处于 eval 模式（BatchNorm 不更新），且用 no_grad 包裹前向传播
    - 梯度仅回传至活性模型参数，BBB 预测器不参与参数更新
    """
    model.train()
    bbb_model.eval()
    total_loss = 0
    total_act_loss = 0
    total_bbb_loss = 0
    total_constraint_loss = 0
    n_batches = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        # 活性模型前向传播（Multi-Modal 返回元组，Baseline 返回单值）
        if hasattr(model, 'forward'):
            if isinstance(model, MultiModalASynPredictor):
                pred_activity, _ = model(batch)
            else:
                pred_activity = model(batch)
        else:
            pred_activity = model(batch)
        # BBB 模型前向传播（冻结，不计算梯度，保证预测分数稳定）
        with torch.no_grad():
            pred_bbb, _ = bbb_model(batch)
        # 对抗屏障损失（α-Syn 数据集无 BBB 真值，true_bbb=None）
        loss, loss_dict = criterion(
            pred_activity=pred_activity,
            true_activity=batch.y,
            pred_bbb=pred_bbb,
            true_bbb=None
        )
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_act_loss += loss_dict['act_loss']
        total_bbb_loss += loss_dict.get('bbb_loss', 0.0)
        total_constraint_loss += loss_dict['constraint_loss']
        n_batches += 1
    return {
        'total_loss': total_loss / n_batches,
        'act_loss': total_act_loss / n_batches,
        'bbb_loss': total_bbb_loss / n_batches,
        'constraint_loss': total_constraint_loss / n_batches
    }
def evaluate_epoch(model, bbb_model, loader, device, act_threshold=0.5, bbb_threshold=0.5):
    """评估联合模型：活性指标 + 双满足率 + 活性分子中 BBB+ 比例。

    Args:
        act_threshold: 活性预测概率阈值，默认 0.5（来自 config.yaml: loss.activity_prob_threshold）
        bbb_threshold: BBB 预测概率阈值，默认 0.5（来自 config.yaml: loss.bbb_prob_threshold）
    """
    model.eval()
    bbb_model.eval()
    all_preds_act = []
    all_preds_bbb = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            if isinstance(model, MultiModalASynPredictor):
                pred_activity, _ = model(batch)
            else:
                pred_activity = model(batch)
            pred_bbb, _ = bbb_model(batch)
            all_preds_act.extend(pred_activity.cpu().numpy())
            all_preds_bbb.extend(pred_bbb.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    activity_metrics = evaluate_all(
        np.array(all_labels),
        np.array(all_preds_act)
    )
    preds_act = np.array(all_preds_act)
    preds_bbb = np.array(all_preds_bbb)
    labels = np.array(all_labels)
    # 双满足率：活性>阈值 且 BBB>阈值，是联合优化的核心评估指标
    dual_satisfied = (preds_act > act_threshold) & (preds_bbb > bbb_threshold)
    dual_satisfaction_rate = dual_satisfied.mean()
    # 活性分子中 BBB+ 比例：评估活性模型在满足活性时是否兼顾 BBB
    active_mask = labels > act_threshold
    if active_mask.sum() > 0:
        active_bbb_rate = (preds_bbb[active_mask] > bbb_threshold).mean()
    else:
        active_bbb_rate = 0.0
    return {
        **activity_metrics,
        'dual_satisfaction_rate': dual_satisfaction_rate,
        'active_bbb_rate': active_bbb_rate,
        'mean_bbb_score': preds_bbb.mean()
    }
def main(args):
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    set_seed(config['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() and config['device'] == 'cuda' else 'cpu')
    print(f"Using device: {device}")
    # 数据路径：优先用 CLI 参数，缺省时回退到 config.data.processed_dir 下的默认文件名
    processed_dir = str(resolve(config.get('data', {}).get('processed_dir', 'data/processed')))
    train_csv = args.train_csv or f"{processed_dir}/asyn_agg_train.csv"
    val_csv = args.val_csv or f"{processed_dir}/asyn_agg_val.csv"
    test_csv = args.test_csv or f"{processed_dir}/asyn_agg_test.csv"

    train_dataset = MolecularDataset(
        train_csv,
        smiles_column="canonical_smiles",
        label_column="active"
    )
    val_dataset = MolecularDataset(
        val_csv,
        smiles_column="canonical_smiles",
        label_column="active"
    )
    test_dataset = MolecularDataset(
        test_csv,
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
    print("\nLoading frozen BBB predictor...")
    bbb_model = BBBPredictor(
        node_dim=config['graph']['node_dim'],
        edge_dim=config['graph']['edge_dim'],
        hidden_dim=config['bbb']['hidden_dim'],
        num_heads=config['bbb']['num_heads'],
        dropout=config['bbb']['dropout']
    ).to(device)
    # BBB 预测器权重路径：优先用 CLI 参数，缺省时用 config 的 checkpoint_dir 下默认文件
    checkpoint_dir = str(resolve(config.get('logging', {}).get('checkpoint_dir', 'results/checkpoints')))
    bbb_ckpt_path = args.bbb_checkpoint or f"{checkpoint_dir}/bbb_predictor_epoch89.pt"
    print(f"  Loading BBB checkpoint from: {bbb_ckpt_path}")
    bbb_checkpoint = torch.load(bbb_ckpt_path, map_location=device, weights_only=False)
    bbb_model.load_state_dict(bbb_checkpoint['model_state_dict'])
    # 冻结 BBB 预测器：联合训练时仅作为"裁判"提供 BBB 分数，不更新参数
    for param in bbb_model.parameters():
        param.requires_grad = False
    print(f"✓ BBB predictor loaded and frozen")
    print(f"  AUROC: {bbb_checkpoint.get('metric_value', 'N/A')}")
    if args.use_multimodal:
        print("\nUsing Multi-Modal model...")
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
        if args.load_pretrained:
            print(f"Loading pretrained weights from: {args.load_pretrained}")
            pretrained = torch.load(args.load_pretrained, map_location=device, weights_only=False)
            model.load_state_dict(pretrained['model_state_dict'])
    else:
        print("\nUsing Baseline model...")
        model = MGATGraphSAGEBaseline(
            node_dim=config['graph']['node_dim'],
            edge_dim=config['graph']['edge_dim'],
            hidden_dim=config['baseline']['hidden_dim'],
            num_heads=config['baseline']['num_heads'],
            dropout=config['baseline']['dropout']
        ).to(device)
        if args.load_pretrained:
            print(f"Loading pretrained weights from: {args.load_pretrained}")
            pretrained = torch.load(args.load_pretrained, map_location=device, weights_only=False)
            model.load_state_dict(pretrained['model_state_dict'])
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    # 从 config 读取双目标阈值，避免硬编码（config.yaml: loss.activity_prob_threshold / bbb_prob_threshold）
    act_threshold = config.get('loss', {}).get('activity_prob_threshold', 0.5)
    bbb_threshold = config.get('loss', {}).get('bbb_prob_threshold', 0.5)
    criterion = AdversarialBarrierLoss(
        alpha=config['loss']['adversarial_alpha'],
        beta=config['loss']['adversarial_beta'],
        gamma=config['loss']['adversarial_gamma'],
        bbb_threshold=bbb_threshold,
        activity_threshold=act_threshold
    )
    print(f"\nAdversarial Barrier Loss hyperparameters:")
    print(f"  α (activity weight): {config['loss']['adversarial_alpha']}")
    print(f"  β (BBB weight): {config['loss']['adversarial_beta']}")
    print(f"  γ (constraint weight): {config['loss']['adversarial_gamma']}")
    print(f"  activity_threshold: {act_threshold} | bbb_threshold: {bbb_threshold}")
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['training']['max_epochs']
    )
    exp_name = "joint_bbb_multimodal" if args.use_multimodal else "joint_bbb_baseline"
    logger = ExperimentLogger(experiment_name=exp_name)
    checkpoint_mgr = CheckpointManager()
    best_val_auroc = 0.0
    best_dual_satisfaction = 0.0
    patience_counter = 0
    print("\nStarting training with BBB constraint...")
    for epoch in range(config['training']['max_epochs']):
        train_metrics = train_epoch(model, bbb_model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate_epoch(model, bbb_model, val_loader, device,
                                     act_threshold=act_threshold, bbb_threshold=bbb_threshold)
        logger.log(
            epoch=epoch,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()}
        )
        if epoch % 5 == 0 or epoch < 10:
            print(f"Epoch {epoch:3d} | "
                  f"Total Loss: {train_metrics['total_loss']:.4f} | "
                  f"Act Loss: {train_metrics['act_loss']:.4f} | "
                  f"Constraint: {train_metrics['constraint_loss']:.4f} | "
                  f"Val AUROC: {val_metrics['AUROC']:.4f} | "
                  f"Dual-Sat: {val_metrics['dual_satisfaction_rate']:.4f}")
        # 模型选择：以验证集 AUROC 为主，同时记录双满足率
        if val_metrics['AUROC'] > best_val_auroc:
            best_val_auroc = val_metrics['AUROC']
            best_dual_satisfaction = val_metrics['dual_satisfaction_rate']
            checkpoint_mgr.save(
                model, optimizer, epoch,
                metric_value=best_val_auroc,
                experiment_name=exp_name,
                scheduler=scheduler,
                dual_satisfaction_rate=best_dual_satisfaction
            )
            patience_counter = 0
            print(f"  → New best AUROC: {best_val_auroc:.4f}, Dual-Sat: {best_dual_satisfaction:.4f}")
        else:
            patience_counter += 1
        if patience_counter >= config['training']['early_stopping_patience']:
            print(f"\nEarly stopping at epoch {epoch}")
            break
        scheduler.step()
    print("\n" + "=" * 60)
    print("Final Evaluation on Test Set")
    print("=" * 60)
    best_checkpoint = checkpoint_mgr.get_best_checkpoint()
    if best_checkpoint:
        checkpoint_mgr.load(best_checkpoint, model, device=device)
    test_metrics = evaluate_epoch(model, bbb_model, test_loader, device,
                                  act_threshold=act_threshold, bbb_threshold=bbb_threshold)
    print(f"\n{'=' * 50}")
    print(f"Joint α-Syn + BBB Model - Test Set Results")
    print(f"{'=' * 50}")
    print(f"  Activity AUROC         : {test_metrics['AUROC']:.4f}")
    print(f"  Activity AUPRC         : {test_metrics['AUPRC']:.4f}")
    print(f"  Dual-Satisfaction Rate : {test_metrics['dual_satisfaction_rate']:.4f}")
    print(f"  Active→BBB+ Rate       : {test_metrics['active_bbb_rate']:.4f}")
    print(f"  Mean BBB Score         : {test_metrics['mean_bbb_score']:.4f}")
    print(f"{'=' * 50}")
    print(f"\n✓ Training complete!")
    print(f"  Best validation AUROC: {best_val_auroc:.4f}")
    print(f"  Best dual-satisfaction: {best_dual_satisfaction:.4f}")
    print(f"  Model saved at: {best_checkpoint}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(resolve("configs", "config.yaml")))
    parser.add_argument("--use_multimodal", action="store_true",
                        help="Use multi-modal model instead of baseline")
    parser.add_argument("--load_pretrained", type=str, default=None,
                        help="Path to pretrained model checkpoint")
    parser.add_argument("--bbb_checkpoint", type=str, default=None,
                        help="冻结的 BBB 预测器权重路径，缺省时用 {config.logging.checkpoint_dir}/bbb_predictor_epoch89.pt")
    parser.add_argument("--train_csv", type=str, default=None,
                        help="α-Syn 训练集 CSV 路径，缺省时用 {config.data.processed_dir}/asyn_agg_train.csv")
    parser.add_argument("--val_csv", type=str, default=None,
                        help="α-Syn 验证集 CSV 路径")
    parser.add_argument("--test_csv", type=str, default=None,
                        help="α-Syn 测试集 CSV 路径")
    args = parser.parse_args()
    main(args)
