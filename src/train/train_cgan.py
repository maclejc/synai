import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import yaml
import argparse
from pathlib import Path
import sys
from tqdm import tqdm
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.models.cgan import (
    CGANGenerator,
    CGANDiscriminator,
    WGANGPLoss,
    gradient_penalty,
    compute_ecfp4_fingerprint,
    fingerprint_to_smiles
)
from src.models.baseline import MGATGraphSAGEBaseline
from src.models.multimodal import MultiModalASynPredictor
from src.models.bbb_gat import BBBPredictor
from src.data.dataset import MolecularDataset
from src.utils.seed import set_seed
from src.utils.logger import ExperimentLogger
from src.utils.checkpoint import CheckpointManager
from src.utils.paths import resolve
class FingerprintDataset(Dataset):
    """CGAN 训练数据集：将 SMILES 转为 ECFP4 指纹，并以 [activity, bbb] 作为条件向量。

    若 bbb_column 缺失，则用 activity 作为 bbb 占位（仅用于无条件场景，实际场景应传入 predicted_bbb）。
    """
    def __init__(self, csv_path, smiles_column="canonical_smiles",
                 activity_column="active", bbb_column=None):
        self.df = pd.read_csv(csv_path)
        self.smiles_column = smiles_column
        self.activity_column = activity_column
        self.bbb_column = bbb_column
        print(f"Computing ECFP4 fingerprints for {len(self.df)} molecules...")
        smiles_list = self.df[smiles_column].tolist()
        self.fingerprints = compute_ecfp4_fingerprint(smiles_list)
        self.activity_labels = torch.tensor(
            self.df[activity_column].values, dtype=torch.float32
        )
        if bbb_column and bbb_column in self.df.columns:
            self.bbb_labels = torch.tensor(
                self.df[bbb_column].values, dtype=torch.float32
            )
        else:
            self.bbb_labels = None
        print(f"✓ Dataset loaded: {len(self)} samples")
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        fingerprint = self.fingerprints[idx]
        activity = self.activity_labels[idx]
        if self.bbb_labels is not None:
            bbb = self.bbb_labels[idx]
        else:
            bbb = activity
        # 条件向量 = [activity, bbb]，CGAN 据此实现可控生成
        condition = torch.tensor([activity, bbb], dtype=torch.float32)
        return fingerprint, condition
def predict_bbb_for_dataset(dataset, bbb_model, device, batch_size=128):
    """用冻结的 BBB 预测器为 α-Syn 分子批量预测 BBB 穿透概率。"""
    from torch_geometric.loader import DataLoader
    bbb_model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_preds = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred_bbb, _ = bbb_model(batch)
            all_preds.extend(pred_bbb.cpu().numpy())
    return torch.tensor(all_preds, dtype=torch.float32)
def train_epoch(generator, discriminator, dataloader, g_optimizer, d_optimizer,
                loss_fn, device, n_critic=5, sparsity_lambda=0.0, sparsity_target=0.15):
    """WGAN-GP 训练一个 epoch：判别器更新 n_critic 次后，生成器更新 1 次。

    Args:
        n_critic: 每轮生成器更新前判别器更新次数（来自 config.yaml: cgan.n_critic，默认 5）
        sparsity_lambda: 抗模式坍缩系数, 强制生成指纹 bit 密度趋近 sparsity_target
        sparsity_target: 目标 bit 密度 (真实 ECFP4 约 0.10-0.20)
    """
    generator.train()
    discriminator.train()
    total_d_loss = 0
    total_g_loss = 0
    total_gp = 0
    n_batches = 0
    for real_fp, condition in dataloader:
        batch_size = real_fp.size(0)
        real_fp = real_fp.to(device)
        condition = condition.to(device)
        # === 训练判别器 n_critic 次 ===
        for _ in range(n_critic):
            d_optimizer.zero_grad()
            z = torch.randn(batch_size, generator.latent_dim).to(device)
            fake_fp = generator(z, condition)
            d_real = discriminator(real_fp, condition)
            d_fake = discriminator(fake_fp.detach(), condition)
            gp = gradient_penalty(discriminator, real_fp, fake_fp.detach(), condition, device)
            d_loss = loss_fn.discriminator_loss(d_real, d_fake, gp)
            d_loss.backward()
            d_optimizer.step()
            total_d_loss += d_loss.item()
            total_gp += gp.item()
        # === 训练生成器 1 次 ===
        g_optimizer.zero_grad()
        z = torch.randn(batch_size, generator.latent_dim).to(device)
        fake_fp = generator(z, condition)
        d_fake = discriminator(fake_fp, condition)
        g_loss = loss_fn.generator_loss(d_fake)
        # 抗模式坍缩: 约束生成指纹的 bit 密度趋近真实分布
        if sparsity_lambda > 0:
            bit_density = fake_fp.mean()
            sparsity_penalty = (bit_density - sparsity_target).abs()
            g_loss = g_loss + sparsity_lambda * sparsity_penalty
        g_loss.backward()
        g_optimizer.step()
        total_g_loss += g_loss.item()
        n_batches += 1
    return {
        'd_loss': total_d_loss / (n_batches * n_critic),
        'g_loss': total_g_loss / n_batches,
        'gp': total_gp / (n_batches * n_critic)
    }
def generate_samples(generator, device, n_samples=100, condition_target=(1.0, 1.0)):
    """以指定条件生成分子指纹。condition_target=(1.0, 1.0) → 高活性 + 高 BBB。"""
    generator.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, generator.latent_dim).to(device)
        condition = torch.tensor(
            [condition_target] * n_samples, dtype=torch.float32
        ).to(device)
        fake_fp = generator(z, condition)
    return fake_fp
def main(args):
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    set_seed(config['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() and config['device'] == 'cuda' else 'cpu')
    print(f"Using device: {device}")
    # 路径：优先用 CLI 参数，缺省时回退到 config 的默认目录
    processed_dir = str(resolve(config.get('data', {}).get('processed_dir', 'data/processed')))
    checkpoint_dir = str(resolve(config.get('logging', {}).get('checkpoint_dir', 'results/checkpoints')))
    results_dir = str(resolve(config.get('logging', {}).get('results_dir', 'results')))
    train_csv = args.train_csv or f"{processed_dir}/asyn_agg_train.csv"
    bbb_ckpt_path = args.bbb_checkpoint or f"{checkpoint_dir}/bbb_predictor_epoch89.pt"
    augmented_path = f"{processed_dir}/asyn_agg_train_with_bbb.csv"
    samples_path = f"{results_dir}/cgan_generated_samples.csv"
    print("\n" + "=" * 60)
    print("Step 1: Predicting BBB permeability for α-Syn molecules")
    print("=" * 60)
    asyn_dataset = MolecularDataset(
        train_csv,
        smiles_column="canonical_smiles",
        label_column="active"
    )
    bbb_model = BBBPredictor(
        node_dim=config['graph']['node_dim'],
        edge_dim=config['graph']['edge_dim'],
        hidden_dim=config['bbb']['hidden_dim'],
        num_heads=config['bbb']['num_heads'],
        dropout=config['bbb']['dropout']
    ).to(device)
    print(f"  Loading BBB checkpoint from: {bbb_ckpt_path}")
    bbb_checkpoint = torch.load(bbb_ckpt_path, map_location=device, weights_only=False)
    bbb_model.load_state_dict(bbb_checkpoint['model_state_dict'])
    print(f"✓ BBB predictor loaded (AUROC: {bbb_checkpoint.get('metric_value', 'N/A')})")
    # 用冻结的 BBB 预测器为 α-Syn 分子预测 BBB 分数，作为 CGAN 的条件标签
    bbb_predictions = predict_bbb_for_dataset(asyn_dataset, bbb_model, device)
    print(f"✓ BBB predictions: mean={bbb_predictions.mean():.3f}, std={bbb_predictions.std():.3f}")
    # 将预测的 BBB 分数写回训练集，构建增强数据集
    df_train = pd.read_csv(train_csv)
    df_train['predicted_bbb'] = bbb_predictions.numpy()
    df_train.to_csv(augmented_path, index=False)
    print(f"✓ Saved augmented dataset to {augmented_path}")
    print("\n" + "=" * 60)
    print("Step 2: Creating fingerprint dataset")
    print("=" * 60)
    fp_dataset = FingerprintDataset(
        augmented_path,
        smiles_column="canonical_smiles",
        activity_column="active",
        bbb_column="predicted_bbb"
    )
    fp_dataloader = DataLoader(
        fp_dataset,
        batch_size=config['cgan']['batch_size'],
        shuffle=True,
        num_workers=0,
        drop_last=True
    )
    print("\n" + "=" * 60)
    print("Step 3: Creating CGAN models")
    print("=" * 60)
    # 生成器：噪声(128) + 条件(2) → 2048 维 ECFP4 指纹
    generator = CGANGenerator(
        latent_dim=config['cgan']['latent_dim'],
        condition_dim=2,
        output_dim=2048,
        hidden_dims=config['cgan']['generator_hidden']
    ).to(device)
    # 判别器：指纹(2048) + 条件(2) → 真假评分
    discriminator = CGANDiscriminator(
        fingerprint_dim=2048,
        condition_dim=2,
        hidden_dims=config['cgan']['discriminator_hidden']
    ).to(device)
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    # Adam 优化器：GAN 推荐 beta1=0.5（config.yaml: cgan.beta1），判别器学习率高于生成器
    g_optimizer = optim.Adam(
        generator.parameters(),
        lr=config['cgan']['g_lr'],
        betas=(config['cgan']['beta1'], config['cgan']['beta2'])
    )
    d_optimizer = optim.Adam(
        discriminator.parameters(),
        lr=config['cgan']['d_lr'],
        betas=(config['cgan']['beta1'], config['cgan']['beta2'])
    )
    loss_fn = WGANGPLoss(lambda_gp=config['cgan']['lambda_gp'])
    logger = ExperimentLogger(experiment_name="cgan")
    checkpoint_mgr = CheckpointManager()
    print("\n" + "=" * 60)
    print("Step 4: Training CGAN")
    print("=" * 60)
    best_g_loss = float('inf')
    for epoch in range(config['cgan']['epochs']):
        metrics = train_epoch(
            generator, discriminator, fp_dataloader,
            g_optimizer, d_optimizer, loss_fn, device,
            n_critic=config['cgan']['n_critic']
        )
        logger.log(
            epoch=epoch,
            **{f"train_{k}": v for k, v in metrics.items()}
        )
        if epoch % 10 == 0 or epoch < 20:
            print(f"Epoch {epoch:3d} | "
                  f"D Loss: {metrics['d_loss']:.4f} | "
                  f"G Loss: {metrics['g_loss']:.4f} | "
                  f"GP: {metrics['gp']:.4f}")
        if epoch % 50 == 0 or epoch == config['cgan']['epochs'] - 1:
            checkpoint_mgr.save(
                generator, g_optimizer, epoch,
                metric_value=metrics['g_loss'],
                experiment_name="cgan_generator",
                scheduler=None
            )
            checkpoint_mgr.save(
                discriminator, d_optimizer, epoch,
                metric_value=metrics['d_loss'],
                experiment_name="cgan_discriminator",
                scheduler=None
            )
        if metrics['g_loss'] < best_g_loss:
            best_g_loss = metrics['g_loss']
    print("\n" + "=" * 60)
    print("Step 5: Generating samples")
    print("=" * 60)
    # 以 [1.0, 1.0]（高活性 + 高 BBB）为条件生成 1000 个分子指纹
    generated_fps = generate_samples(
        generator, device,
        n_samples=1000,
        condition_target=(1.0, 1.0)
    )
    print(f"✓ Generated {len(generated_fps)} fingerprints")
    print(f"  Mean bit value: {generated_fps.mean():.3f}")
    print(f"  Sparsity: {(generated_fps < 0.5).float().mean():.3f}")
    print("\nFinding nearest neighbor SMILES...")
    # 通过 Tanimoto 相似度将生成指纹检索回真实 SMILES（取 Top-3）
    reference_smiles = df_train['canonical_smiles'].tolist()
    sample_results = []
    for i in range(min(10, len(generated_fps))):
        neighbors = fingerprint_to_smiles(generated_fps[i], reference_smiles, k=3)
        sample_results.append({
            'generated_idx': i,
            'top1_smiles': neighbors[0][0],
            'top1_similarity': neighbors[0][1],
            'top2_smiles': neighbors[1][0],
            'top2_similarity': neighbors[1][1],
            'top3_smiles': neighbors[2][0],
            'top3_similarity': neighbors[2][1]
        })
    results_df = pd.DataFrame(sample_results)
    results_df.to_csv(samples_path, index=False)
    print(f"\n✓ Saved generated samples to {samples_path}")
    print("\nSample results (Top 5):")
    for i, row in results_df.head(5).iterrows():
        print(f"\nGenerated {i}:")
        print(f"  Nearest: {row['top1_smiles']} (similarity: {row['top1_similarity']:.3f})")
    print(f"\n✓ Training complete!")
    print(f"  Best generator loss: {best_g_loss:.4f}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(resolve("configs", "config.yaml")))
    parser.add_argument("--train_csv", type=str, default=None,
                        help="α-Syn 训练集 CSV 路径，缺省时用 {config.data.processed_dir}/asyn_agg_train.csv")
    parser.add_argument("--bbb_checkpoint", type=str, default=None,
                        help="冻结的 BBB 预测器权重路径，缺省时用 {config.logging.checkpoint_dir}/bbb_predictor_epoch89.pt")
    args = parser.parse_args()
    main(args)
