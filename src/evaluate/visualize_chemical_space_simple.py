"""简化版化学空间可视化模块(基于 PCA，不依赖 RDKit)。

本模块是 visualize_chemical_space.py 的轻量替代方案，适用于无法安装 RDKit
的环境(如某些 CI 或受限部署)。它通过纯字符串统计生成"简单指纹"，再用 PCA
降维到 2D，绘制与完整版类似的化学空间散点图。

与完整版(UMAP+RDKit)的差异：
  - 指纹：用 SMILES 字符串统计(原子计数、键计数等)代替 Morgan 圆形指纹。
    局限性：简单指纹只反映"有哪些原子/符号"及数量，无法捕捉子结构连通性
    与立体化学环境，因此化学空间的区分度弱于 Morgan 指纹。
  - 降维：用 PCA(线性、保全局方差)代替 UMAP(非线性、保局部邻域结构)。
    PCA 能给出可解释的方差解释率，但对非线性流形的刻画不如 UMAP。
  - 描述符：MW/LogP 用经验公式粗略估算，而非 RDKit 的精确计算。

适用于快速预览化学空间分布；正式分析建议使用完整版。
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.paths import resolve
def generate_simple_fingerprints(smiles_list):
    """通过统计 SMILES 字符串特征生成简单分子指纹。

    该方法不依赖 RDKit，仅统计 SMILES 中各原子/键/环符号的出现次数作为特征。
    局限性：无法区分同分异构体、无法捕捉子结构连通性与立体化学，
    区分能力远弱于 Morgan 指纹，仅适用于无 RDKit 环境下的粗略化学空间预览。

    参数:
        smiles_list: SMILES 字符串列表。
    返回:
        形状 (n_molecules, 13) 的特征数组，每列对应一种符号的计数。
    """
    features = []
    for smiles in smiles_list:
        feat_dict = {
            'length': len(smiles),
            'C_count': smiles.count('C'),
            'N_count': smiles.count('N'),
            'O_count': smiles.count('O'),
            'S_count': smiles.count('S'),
            'F_count': smiles.count('F'),
            'Cl_count': smiles.count('Cl'),
            'Br_count': smiles.count('Br'),
            'double_bond': smiles.count('='),
            'triple_bond': smiles.count('#'),
            'ring_count': smiles.count('1') + smiles.count('2'),
            'aromatic': smiles.count('c') + smiles.count('n') + smiles.count('o'),
            'branch_count': smiles.count('('),
        }
        features.append(list(feat_dict.values()))
    return np.array(features)
def estimate_molecular_weight(smiles):
    """根据 SMILES 中各原子计数粗略估算分子量。

    不依赖 RDKit，仅按原子符号计数乘以近似原子量累加。
    注意：SMILES 中通常省略氢，这里对碳额外加 2(H) 作为粗略补偿，
    结果只是量级估计，不可用于精确分析。

    参数:
        smiles: SMILES 字符串。
    返回:
        估算的分子量(标量)。
    """
    weights = {
        'C': 12, 'N': 14, 'O': 16, 'S': 32,
        'F': 19, 'Cl': 35.5, 'Br': 80, 'I': 127,
        'P': 31, 'H': 1
    }
    total_weight = 0
    for atom, weight in weights.items():
        total_weight += smiles.count(atom) * weight
    # SMILES 中氢通常省略，对每个碳粗略补 2 个氢(经验补偿)
    total_weight += smiles.count('C') * 2
    return total_weight
def estimate_logp(smiles):
    """根据 SMILES 中亲脂/亲水原子计数粗略估算 LogP(亲脂性)。

    不依赖 RDKit，用经验加权：碳/氯/溴计入亲脂项，氧/氮/硫计入亲水项，
    差值乘以系数得到 LogP 估计。结果仅为量级参考，与 RDKit 的 MolLogP 有偏差。

    参数:
        smiles: SMILES 字符串。
    返回:
        估算的 LogP(标量)。
    """
    lipophilic = smiles.count('C') + smiles.count('Cl') * 0.5 + smiles.count('Br') * 0.7
    hydrophilic = smiles.count('O') + smiles.count('N') * 0.5 + smiles.count('S') * 0.3
    logp = (lipophilic - hydrophilic) * 0.1
    return logp
def plot_pca_chemical_space(df, output_dir=str(resolve("results", "figures"))):
    """用 PCA 将简单指纹降维到 2D，绘制化学空间散点图(共四张)。

    四张图分别按 活性 / 分子量 / LogP / 活性+BBB 着色。与 UMAP 版相比，
    PCA 是线性方法、保留全局方差结构并能给出方差解释率，但无法刻画非线性流形。
    横纵轴标注 PC1/PC2 的方差解释比例，便于判断降维保留了多少信息。

    参数:
        df: 含 'canonical_smiles'、'active' 列的 DataFrame；可选 'predicted_bbb'。
        output_dir: 图片输出目录。
    返回:
        附带 PC1/PC2/MW_est/LogP_est 列的 DataFrame(供后续分布图复用)。
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print("Computing molecular fingerprints...")
    fingerprints = generate_simple_fingerprints(df['canonical_smiles'].tolist())
    print("Running PCA dimensionality reduction...")
    # 标准化(去均值除以标准差)：PCA 对特征尺度敏感，需先标准化
    scaler = StandardScaler()
    fingerprints_scaled = scaler.fit_transform(fingerprints)
    pca = PCA(n_components=2, random_state=42)
    embedding = pca.fit_transform(fingerprints_scaled)
    df = df.copy()
    df['PC1'] = embedding[:, 0]
    df['PC2'] = embedding[:, 1]
    print("Estimating molecular properties...")
    df['MW_est'] = df['canonical_smiles'].apply(estimate_molecular_weight)
    df['LogP_est'] = df['canonical_smiles'].apply(estimate_logp)
    print(f"\nPCA explained variance:")
    print(f"  PC1: {pca.explained_variance_ratio_[0]:.1%}")
    print(f"  PC2: {pca.explained_variance_ratio_[1]:.1%}")
    print(f"  Total: {pca.explained_variance_ratio_.sum():.1%}")
    # ---- 图 1：按活性着色 ----
    print("\n[1/4] Generating activity-colored PCA...")
    fig, ax = plt.subplots(figsize=(10, 8))
    inactive_mask = df['active'] == 0
    active_mask = df['active'] == 1
    ax.scatter(df[inactive_mask]['PC1'], df[inactive_mask]['PC2'],
               c='#8C8C8C', s=40, alpha=0.7, label='Inactive',
               edgecolors='white', linewidth=0.5)
    ax.scatter(df[active_mask]['PC1'], df[active_mask]['PC2'],
               c='#C44E52', s=40, alpha=0.7, label='Active',
               edgecolors='black', linewidth=0.8)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
    ax.set_title('Chemical Space - Activity (PCA)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best', framealpha=0.9)
    ax.grid(alpha=0.3, linestyle='--')
    # 画零轴线，便于参照 PCA 投影原点
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    ax.axvline(x=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/pca_activity.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/pca_activity.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_dir}/pca_activity.pdf")
    # ---- 图 2：按分子量着色 ----
    print("\n[2/4] Generating MW-colored PCA...")
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(df['PC1'], df['PC2'],
                        c=df['MW_est'], s=40, alpha=0.7,
                        cmap='viridis', edgecolors='black', linewidth=0.3)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Estimated Molecular Weight', fontsize=11)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
    ax.set_title('Chemical Space - Molecular Weight (PCA)', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3, linestyle='--')
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    ax.axvline(x=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/pca_mw.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/pca_mw.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_dir}/pca_mw.pdf")
    # ---- 图 3：按 LogP(亲脂性)着色 ----
    print("\n[3/4] Generating LogP-colored PCA...")
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(df['PC1'], df['PC2'],
                        c=df['LogP_est'], s=40, alpha=0.7,
                        cmap='RdYlGn', edgecolors='black', linewidth=0.3)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Estimated LogP', fontsize=11)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
    ax.set_title('Chemical Space - Lipophilicity (PCA)', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3, linestyle='--')
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    ax.axvline(x=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/pca_logp.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/pca_logp.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_dir}/pca_logp.pdf")
    # ---- 图 4：按活性+BBB 双条件联合着色 ----
    if 'predicted_bbb' in df.columns:
        print("\n[4/4] Generating BBB-colored PCA...")
        fig, ax = plt.subplots(figsize=(10, 8))
        # 默认设为最不利类别，再按条件逐步覆盖更优类别
        df['category'] = 'Inactive & BBB-'
        df.loc[(df['active'] == 1) & (df['predicted_bbb'] < 0.5), 'category'] = 'Active & BBB-'
        df.loc[(df['active'] == 0) & (df['predicted_bbb'] >= 0.5), 'category'] = 'Inactive & BBB+'
        # 治疗中枢神经疾病需同时满足活性能透过 BBB，此为最优象限
        df.loc[(df['active'] == 1) & (df['predicted_bbb'] >= 0.5), 'category'] = 'Active & BBB+ ⭐'
        colors = {
            'Inactive & BBB-': '#8C8C8C',
            'Active & BBB-': '#DD8452',
            'Inactive & BBB+': '#4C72B0',
            'Active & BBB+ ⭐': '#C44E52'
        }
        for category, color in colors.items():
            mask = df['category'] == category
            if mask.sum() > 0:
                # 标注各类别样本数，便于判断象限样本量是否充足
                ax.scatter(df[mask]['PC1'], df[mask]['PC2'],
                          c=color, s=50, alpha=0.7, label=f'{category} (n={mask.sum()})',
                          edgecolors='black', linewidth=0.5)
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
        ax.set_title('Chemical Space - Dual Satisfaction (PCA)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10, loc='best', framealpha=0.9)
        ax.grid(alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
        ax.axvline(x=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/pca_dual_satisfaction.pdf", dpi=300, bbox_inches='tight')
        plt.savefig(f"{output_dir}/pca_dual_satisfaction.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: {output_dir}/pca_dual_satisfaction.pdf")
    print("\n✓ PCA chemical space visualization complete!")
    return df
def plot_property_distributions(df, output_dir=str(resolve("results", "figures"))):
    """绘制估算的分子量与 LogP 在活性/非活性两组间的直方图分布。

    参数:
        df: 需含 'MW_est'、'LogP_est'、'active' 列(由 plot_pca_chemical_space 产出)。
        output_dir: 图片输出目录。
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df[df['active']==0]['MW_est'], bins=30, alpha=0.6,
                label='Inactive', color='#8C8C8C')
    axes[0].hist(df[df['active']==1]['MW_est'], bins=30, alpha=0.6,
                label='Active', color='#C44E52')
    axes[0].set_xlabel('Estimated Molecular Weight', fontsize=11)
    axes[0].set_ylabel('Count', fontsize=11)
    axes[0].set_title('MW Distribution', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3, linestyle='--', axis='y')
    axes[1].hist(df[df['active']==0]['LogP_est'], bins=30, alpha=0.6,
                label='Inactive', color='#8C8C8C')
    axes[1].hist(df[df['active']==1]['LogP_est'], bins=30, alpha=0.6,
                label='Active', color='#C44E52')
    axes[1].set_xlabel('Estimated LogP', fontsize=11)
    axes[1].set_ylabel('Count', fontsize=11)
    axes[1].set_title('LogP Distribution', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.3, linestyle='--', axis='y')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/property_distributions.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/property_distributions.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Property distributions saved to {output_dir}/property_distributions.pdf")
def main():
    """主流程：加载训练集(含 BBB 预测)，生成 PCA 化学空间图与属性分布图。

    作为 visualize_chemical_space.py(RDKit+UMAP) 的无依赖替代方案，
    适用于 RDKit 不可用的环境。
    """
    print("=" * 80)
    print("Chemical Space Visualization (PCA-based)")
    print("=" * 80)
    print("\nLoading dataset...")
    df_train = pd.read_csv(str(resolve("data", "processed", "asyn_agg_train.csv")))
    bbb_file = resolve("data", "processed", "asyn_agg_train_with_bbb.csv")
    # 若已生成 BBB 预测文件，则合并 predicted_bbb 列用于联合着色
    if bbb_file.exists():
        print("Loading BBB predictions...")
        df_with_bbb = pd.read_csv(bbb_file)
        if 'predicted_bbb' in df_with_bbb.columns:
            df_train['predicted_bbb'] = df_with_bbb['predicted_bbb']
    print(f"Dataset size: {len(df_train)}")
    print(f"  Active: {df_train['active'].sum()} ({df_train['active'].mean()*100:.1f}%)")
    print(f"  Inactive: {(df_train['active']==0).sum()}")
    # plot_pca_chemical_space 返回附带坐标/估算属性的 df，供后续分布图复用
    df_with_coords = plot_pca_chemical_space(df_train)
    print("\n" + "=" * 80)
    print("Generating property distributions...")
    print("=" * 80)
    plot_property_distributions(df_with_coords)
    print("\n" + "=" * 80)
    print("✓ All visualizations complete!")
    print("=" * 80)
if __name__ == "__main__":
    main()
