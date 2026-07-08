import torch
import torch.nn as nn
import torch.nn.functional as F
class CGANGenerator(nn.Module):
    """CGAN 生成器：以 [噪声 z, 条件 c] 为输入，输出 2048 维 ECFP4 分子指纹。

    条件向量 c = [activity, bbb]，通过拼接条件实现可控生成：
    - c = [1.0, 1.0] → 生成"高活性 + 高 BBB"的分子指纹
    - LayerNorm 稳定训练，LeakyReLU 缓解梯度消失，Sigmoid 输出 [0,1] 模拟二值指纹
    """
    def __init__(self, latent_dim=128, condition_dim=2, output_dim=2048, hidden_dims=[512, 1024, 2048]):
        super().__init__()
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        input_dim = latent_dim + condition_dim    # 噪声与条件拼接后的输入维度
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),          # LayerNorm 比 BatchNorm 更适合 GAN
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.Sigmoid())                # 输出 [0,1]，模拟二值 ECFP4 指纹
        self.net = nn.Sequential(*layers)
    def forward(self, z, condition):
        # 拼接噪声 z 与条件向量 condition，实现条件可控生成
        x = torch.cat([z, condition], dim=-1)
        return self.net(x)
class CGANDiscriminator(nn.Module):
    """CGAN 判别器：以 [指纹, 条件 c] 为输入，输出真假评分（WGAN-GP 无 Sigmoid）。

    Dropout(0.3) 防止判别器过强导致生成器无法学习。
    """
    def __init__(self, fingerprint_dim=2048, condition_dim=2, hidden_dims=[1024, 512, 256]):
        super().__init__()
        self.fingerprint_dim = fingerprint_dim
        self.condition_dim = condition_dim
        input_dim = fingerprint_dim + condition_dim    # 指纹与条件拼接后的输入维度
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))      # 输出单维评分，无激活函数（WGAN-GP）
        self.net = nn.Sequential(*layers)
    def forward(self, fingerprint, condition):
        x = torch.cat([fingerprint, condition], dim=-1)
        return self.net(x)
def gradient_penalty(discriminator, real_fp, fake_fp, condition, device):
    """WGAN-GP 梯度惩罚：约束判别器满足 1-Lipschitz 条件，保证 WGAN 训练稳定。

    GP = E[(‖∇_x̂ D(x̂, c)‖₂ - 1)²]，其中 x̂ 是真实与生成样本间的随机插值点。
    """
    batch_size = real_fp.size(0)
    alpha = torch.rand(batch_size, 1).to(device)
    alpha = alpha.expand_as(real_fp)
    # 在真实与生成样本间随机插值
    interpolated = alpha * real_fp + (1 - alpha) * fake_fp
    interpolated = interpolated.requires_grad_(True)
    d_interpolated = discriminator(interpolated, condition)
    # 计算判别器输出对插值点的梯度
    gradients = torch.autograd.grad(
        outputs=d_interpolated,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interpolated),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    # 惩罚梯度范数偏离 1 的程度
    penalty = ((gradient_norm - 1) ** 2).mean()
    return penalty
class WGANGPLoss:
    """WGAN-GP 损失：判别器最大化真实评分、最小化生成分数 + 梯度惩罚；生成器最大化生成分数。"""
    def __init__(self, lambda_gp=10.0):
        self.lambda_gp = lambda_gp   # 梯度惩罚系数（来自 config.yaml: loss.wgan_lambda_gp）
    def discriminator_loss(self, d_real, d_fake, gp):
        return -d_real.mean() + d_fake.mean() + self.lambda_gp * gp
    def generator_loss(self, d_fake):
        return -d_fake.mean()
def compute_ecfp4_fingerprint(smiles_list, radius=2, n_bits=2048):
    """用 RDKit 计算 Morgan 半径为 radius 的 n_bits 维分子指纹（ECFP4 = radius=2）。"""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    import numpy as np
    fingerprints = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            fp = np.zeros(n_bits)
        else:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, n_bits)
            fp = np.array(fp)
        fingerprints.append(fp)
    return torch.tensor(fingerprints, dtype=torch.float32)
def fingerprint_to_smiles(fingerprint, reference_smiles_list, k=5, radius=2, n_bits=2048):
    """通过 Tanimoto 相似度将生成指纹检索回最接近的 Top-K 真实 SMILES。

    Args:
        fingerprint: 生成的分子指纹张量（[n_bits] 或 [B, n_bits]）
        reference_smiles_list: 参考真实分子 SMILES 列表
        k: 返回最近邻数量
        radius: Morgan 指纹半径（须与生成器训练时一致，默认 2 = ECFP4）
        n_bits: 指纹位数（须与生成器 output_dim 一致，默认 2048）
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit import DataStructs
    import numpy as np
    # 计算参考分子的 Morgan 指纹（使用与生成器一致的 radius/n_bits）
    ref_fps = []
    valid_smiles = []
    for smiles in reference_smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, n_bits)
            ref_fps.append(fp)
            valid_smiles.append(smiles)

    # 将生成指纹（连续 [0,1]）二值化后转为 ExplicitBitVect，用于 Tanimoto 计算
    gen_fp_bits = (fingerprint.cpu().numpy() > 0.5).astype(int)
    gen_fp = DataStructs.ExplicitBitVect(n_bits)
    for i, bit in enumerate(gen_fp_bits):
        if bit:
            gen_fp.SetBit(i)

    # 计算与所有参考分子的 Tanimoto 相似度，取 Top-K
    similarities = [DataStructs.TanimotoSimilarity(gen_fp, ref_fp) for ref_fp in ref_fps]
    top_k_indices = np.argsort(similarities)[::-1][:k]
    top_k_smiles = [valid_smiles[i] for i in top_k_indices]
    top_k_scores = [similarities[i] for i in top_k_indices]
    return list(zip(top_k_smiles, top_k_scores))

if __name__ == "__main__":
    print("Testing CGAN models...")
    generator = CGANGenerator(latent_dim=128, condition_dim=2, output_dim=2048)
    discriminator = CGANDiscriminator(fingerprint_dim=2048, condition_dim=2)
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    batch_size = 32
    z = torch.randn(batch_size, 128)
    condition = torch.rand(batch_size, 2)
    fake_fp = generator(z, condition)
    print(f"\nGenerated fingerprint shape: {fake_fp.shape}")
    print(f"Fingerprint value range: [{fake_fp.min():.3f}, {fake_fp.max():.3f}]")
    d_fake = discriminator(fake_fp, condition)
    print(f"\nDiscriminator output shape: {d_fake.shape}")
    print(f"Discriminator score range: [{d_fake.min():.3f}, {d_fake.max():.3f}]")
    real_fp = torch.rand(batch_size, 2048)
    gp = gradient_penalty(discriminator, real_fp, fake_fp.detach(), condition, 'cpu')
    print(f"\nGradient penalty: {gp.item():.4f}")
    loss_fn = WGANGPLoss(lambda_gp=10.0)
    d_real = discriminator(real_fp, condition)
    d_loss = loss_fn.discriminator_loss(d_real, d_fake, gp)
    g_loss = loss_fn.generator_loss(d_fake)
    print(f"\nDiscriminator loss: {d_loss.item():.4f}")
    print(f"Generator loss: {g_loss.item():.4f}")
    print("\n✓ CGAN models test passed!")
