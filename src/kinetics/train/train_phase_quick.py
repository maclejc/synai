"""
蛋白质聚集动力学 - 相分类器训练脚本

功能：训练一个神经网络模型，根据实验条件（α-synuclein浓度、DMPS浓度、比例）和时间点，
      预测蛋白质聚集所处的三个阶段：
      - Phase 0: 延滞期（lag）
      - Phase 1: 增长期（growth）
      - Phase 2: 平台期（plateau）

数据集：
  - data/processed/kinetics/phase_labels.csv  包含每个时间点的相标签
  - data/processed/kinetics/all_curves_meta.csv 曲线元数据（含excluded标记）

输出：
  - results/checkpoints/kinetics/phase_classifier_best.pt  最佳模型权重
"""

import os

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from src.kinetics.models.phase_classifier import PhaseClassifier, PhaseLoss
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def load_kinetics_config(config_path=None):
    """加载 kinetics 配置段（含归一化常数、模型/训练/损失超参数）。

    参数:
        config_path: 配置文件路径，默认为 configs/config.yaml（基于项目根目录）。

    返回:
        kin_cfg: kinetics 配置字典。
    """
    if config_path is None:
        project_root = Path(__file__).resolve().parents[3]
        config_path = project_root / 'configs' / 'config.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return cfg['kinetics']


class PhaseDataset(Dataset):
    """
    蛋白质聚集相分类数据集

    从原始动力学数据中构建训练样本，每个样本包含：
      - 4维特征：[asyn浓度, dmps浓度, 比例, 时间]（均归一化到[0,1]附近）
      - 标签：聚集阶段（0=lag, 1=growth, 2=plateau）
      - 回归目标：两个相变时间点（lag→growth, growth→plateau），归一化

    参数：
      df: 包含phase标签的完整数据DataFrame
      curve_ids: 要包含的曲线ID列表
      subsample: 是否对长曲线进行欠采样以平衡类别（训练集用True，测试集用False）
      norm: 归一化常数字典，含 asyn_max/dmps_max/ratio_max/time_max
      subsample_cfg: 欠采样配置，含 threshold 与各阶段采样上限
    """
    def __init__(self, df, curve_ids, subsample=True, norm=None, subsample_cfg=None):
        # 归一化常数默认值与 config.yaml:kinetics.normalization 对齐
        if norm is None:
            norm = {'asyn_max': 40.0, 'dmps_max': 500.0, 'ratio_max': 6.67, 'time_max': 216.45}
        if subsample_cfg is None:
            subsample_cfg = {'threshold': 200, 'counts': {'lag': 50, 'growth': 100, 'plateau': 50}}

        samples = []
        for cid in curve_ids:
            sub = df[df['curve_id'] == cid].copy()
            # 过滤掉未标注的样本（phase=-1表示未标注）
            sub = sub[sub['phase'] >= 0]

            # 欠采样策略：平衡三个阶段的样本数量
            # Phase 0(lag)取50个, Phase 1(growth)取100个（增长期更重要）, Phase 2(plateau)取50个
            if subsample and len(sub) > subsample_cfg['threshold']:
                parts = []
                counts = subsample_cfg['counts']
                for phase_id, key in [(0, 'lag'), (1, 'growth'), (2, 'plateau')]:
                    n = counts[key]
                    p = sub[sub['phase'] == phase_id]
                    if len(p) > 0:
                        n_sample = min(n, len(p))
                        parts.append(p.sample(n_sample, random_state=42))
                sub = pd.concat(parts) if parts else sub.sample(min(subsample_cfg['threshold'], len(sub)), random_state=42)

            for _, row in sub.iterrows():
                # 提取实验条件特征，缺失值填0
                asyn = row.get('asyn_uM', 0.0)  # α-synuclein浓度（μM）
                if pd.isna(asyn):
                    asyn = 0.0
                dmps = row.get('dmps_uM', 0.0)  # DMPS浓度（μM）
                if pd.isna(dmps):
                    dmps = 0.0
                ratio = row.get('ratio_value', 0.0)  # 浓度比值
                if pd.isna(ratio):
                    ratio = 0.0
                t = row['time']  # 时间点（小时）

                # 归一化特征到[0,1]附近（除以各特征的最大观测值，常数来自 config.yaml）
                feat = torch.tensor([
                    asyn / norm['asyn_max'],
                    dmps / norm['dmps_max'],
                    ratio / norm['ratio_max'],
                    t / norm['time_max']
                ], dtype=torch.float32)
                label = int(row['phase'])

                # 提取相变时间点（用于回归任务，仅growth阶段样本参与回归损失）
                t_lag = row.get('t_transition_lag2growth', 0.0)
                if pd.isna(t_lag):
                    t_lag = 0.0
                t_plat = row.get('t_transition_growth2plateau', 0.0)
                if pd.isna(t_plat):
                    t_plat = 0.0
                samples.append((feat, label, torch.tensor([t_lag / norm['time_max'], t_plat / norm['time_max']])))
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def train_epoch(model, loader, optimizer, criterion, device):
    """
    训练一个epoch

    参数：
      model: PhaseClassifier模型
      loader: 训练数据DataLoader
      optimizer: Adam优化器
      criterion: PhaseLoss损失函数（交叉熵 + 回归MSE）
      device: cuda/cpu

    返回：
      平均训练损失
    """
    model.train()
    total_loss = 0
    for feats, labels, t_targets in loader:
        feats = feats.to(device)
        labels = labels.to(device)
        t_targets = t_targets.to(device)

        optimizer.zero_grad()
        # 前向传播：同时输出分类logits和回归时间点预测
        logits, t_pred = model(feats)
        # 仅对增长期（phase=1）的样本计算回归损失
        growth_mask = (labels == 1)
        loss = criterion(logits, t_pred, labels, t_targets, growth_mask)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader, device):
    """
    在测试集上评估模型性能

    返回：
      acc: 准确率
      f1_macro: 宏平均F1分数（三类等权）
      all_preds: 所有预测标签
      all_labels: 所有真实标签
    """
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for feats, labels, _ in loader:
            feats = feats.to(device)
            logits, _ = model(feats)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average='macro')
    return acc, f1_macro, all_preds, all_labels

if __name__ == "__main__":
    # ========== 路径配置（基于脚本位置，避免依赖运行时cwd） ==========
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    # train -> kinetics -> src -> project根目录
    project_root = os.path.normpath(os.path.join(BASE_DIR, '..', '..', '..'))

    data_dir = os.path.join(project_root, 'data', 'processed', 'kinetics')
    phase_labels_file = os.path.join(data_dir, 'phase_labels.csv')
    meta_file = os.path.join(data_dir, 'all_curves_meta.csv')

    ckpt_dir = os.path.join(project_root, 'results', 'checkpoints', 'kinetics')
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_file = os.path.join(ckpt_dir, 'phase_classifier_best.pt')

    # ========== 加载配置 ==========
    kin_cfg = load_kinetics_config()
    norm_cfg = kin_cfg['normalization']
    norm = {
        'asyn_max': norm_cfg['asyn_max_uM'],
        'dmps_max': norm_cfg['dmps_max_uM'],
        'ratio_max': norm_cfg['ratio_max'],
        'time_max': norm_cfg['time_max_hours'],
    }
    model_cfg = kin_cfg['model']
    train_cfg = kin_cfg['training']
    loss_cfg = kin_cfg['loss']
    subsample_cfg = kin_cfg['subsample']

    # ========== 设备选择 ==========
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Project root: {project_root}")

    # ========== 数据加载 ==========
    print("Loading data...")
    # phase_labels.csv: 每个时间点的相标签（curve_id, time, phase, 实验条件等）
    df = pd.read_csv(phase_labels_file)
    # all_curves_meta.csv: 曲线元数据，包含excluded标记用于过滤异常曲线
    meta = pd.read_csv(meta_file)

    # ========== 数据划分 ==========
    # 排除标记为异常的曲线，按curve_id随机划分（比例来自 config.yaml）
    valid_ids = meta[~meta['excluded']]['curve_id'].tolist()
    np.random.seed(42)
    np.random.shuffle(valid_ids)
    split = int(len(valid_ids) * train_cfg['train_split'])
    train_ids = valid_ids[:split]
    test_ids = valid_ids[split:]

    print(f"Train curves: {len(train_ids)}, Test curves: {len(test_ids)}")

    # 训练集使用欠采样平衡类别，测试集保留全部数据
    train_ds = PhaseDataset(df, train_ids, subsample=True, norm=norm, subsample_cfg=subsample_cfg)
    test_ds = PhaseDataset(df, test_ids, subsample=False, norm=norm, subsample_cfg=subsample_cfg)

    print(f"Train samples: {len(train_ds)}, Test samples: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=train_cfg['batch_size'], shuffle=True, num_workers=train_cfg['num_workers'])
    test_loader = DataLoader(test_ds, batch_size=train_cfg['batch_size'], shuffle=False, num_workers=train_cfg['num_workers'])

    # ========== 模型、损失函数、优化器 ==========
    model = PhaseClassifier(hidden=model_cfg['hidden_dim'], dropout=model_cfg['dropout']).to(device)
    # 类别权重：增长期样本权重更高，因其对实验最关键（权重来自 config.yaml）
    # reg_lambda：回归损失权重，平衡分类和回归任务
    criterion = PhaseLoss(class_weights=torch.tensor(loss_cfg['class_weights']).to(device), lam=loss_cfg['reg_lambda'])
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg['learning_rate'])

    # ========== 训练循环 ==========
    epochs = train_cfg['epochs']
    print(f"\nTraining Phase Classifier ({epochs} epochs)...")
    best_f1 = 0
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        acc, f1, _, _ = evaluate(model, test_loader, device)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:2d}: Loss={train_loss:.4f}, Acc={acc:.4f}, F1={f1:.4f}")

        # 保存F1最高的模型权重
        if f1 > best_f1:
            best_f1 = f1
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'f1': f1
            }, ckpt_file)

    print(f"\nBest F1: {best_f1:.4f}")

    # ========== 最终评估 ==========
    # 加载最佳权重，输出最终测试集指标和混淆矩阵
    checkpoint = torch.load(ckpt_file, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    acc, f1, preds, labels = evaluate(model, test_loader, device)

    print(f"\nFinal Test Results:")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Macro-F1: {f1:.4f}")

    cm = confusion_matrix(labels, preds)
    print(f"\nConfusion Matrix:")
    print(f"  {cm}")

    print(f"\nModel saved to {ckpt_file}")
