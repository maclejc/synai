"""化学空间可视化模块(基于 UMAP + RDKit)。

本模块使用 RDKit 计算 Morgan 分子指纹与理化描述符，再用 UMAP 将高维指纹
降维到 2D 平面，绘制训练集化合物在化学空间中的分布，并按以下维度着色：
  1) 活性(active) —— 观察活性/非活性分子在化学空间中是否分离；
  2) 分子量(MW)  —— 观察分子量在化学空间中的梯度分布；
  3) LogP         —— 观察亲脂性分布；
  4) 活性+BBB     —— 联合着色，标记同时满足"有活性且能透过血脑屏障"的化合物。

UMAP 选用 jaccard 度量：Morgan 指纹是二值位向量，jaccard 距离衡量两个分子
"共有子结构比例"，是处理二值指纹的标准度量(欧氏距离对稀疏位向量效果较差)。
Morgan 指纹(类似 ECFP)以原子为中心扩展圆形子结构，能捕捉局部化学环境，
是化学信息学中最常用的分子表征之一。

注意：本模块依赖 RDKit 与 umap-learn，二者不可用时相关函数会跳过。
若环境无法安装 RDKit，可使用 visualize_chemical_space_simple.py 作为替代。
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.paths import resolve
# UMAP 与 RDKit 为可选依赖，缺失时仅跳过相关可视化而不报错
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("Warning: UMAP not available. Install with: pip install umap-learn")
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("Warning: RDKit not available.")
def compute_morgan_fingerprints(smiles_list, radius=2, n_bits=2048):
    """计算一组 SMILES 的 Morgan 分子指纹(圆形子结构指纹，类似 ECFP)。

    Morgan 指纹以每个原子为中心、按 radius 扩展圆形邻域，将子结构哈希到位向量中，
    能有效捕捉分子的局部化学环境，是化学信息学中最常用的分子表征。

    参数:
        smiles_list: SMILES 字符串列表。
        radius: Morgan 指纹半径(默认 2，对应 ECFP4)。
        n_bits: 指纹位向量长度(默认 2048)。
    返回:
        形状 (n_molecules, n_bits) 的二值数组；解析失败的 SMILES 返回全零向量。
    """
    if not RDKIT_AVAILABLE:
        raise ImportError("RDKit is required for fingerprint computation")
    fingerprints = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            # 解析失败的 SMILES 用全零向量占位，保持数组形状一致
            fingerprints.append(np.zeros(n_bits))
        else:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, n_bits)
            fingerprints.append(np.array(fp))
    return np.array(fingerprints)
def compute_molecular_descriptors(smiles_list):
    """计算一组 SMILES 的理化描述符(MW/LogP/TPSA/HBA/HBD/RotBonds)。

    参数:
        smiles_list: SMILES 字符串列表。
    返回:
        包含 6 列描述符的 DataFrame；解析失败的 SMILES 各描述符置 0。
    """
    if not RDKIT_AVAILABLE:
        raise ImportError("RDKit is required for descriptor computation")
    descriptors = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            # 解析失败时填 0，保持行数与输入一致
            descriptors.append({
                'MW': 0, 'LogP': 0, 'TPSA': 0,
                'HBA': 0, 'HBD': 0, 'RotBonds': 0
            })
        else:
            descriptors.append({
                'MW': Descriptors.MolWt(mol),
                'LogP': Descriptors.MolLogP(mol),
                'TPSA': Descriptors.TPSA(mol),
                'HBA': Descriptors.NumHAcceptors(mol),
                'HBD': Descriptors.NumHDonors(mol),
                'RotBonds': Descriptors.NumRotatableBonds(mol)
            })
    return pd.DataFrame(descriptors)
def plot_umap_chemical_space(df, output_dir=str(resolve("results", "figures"))):
    """用 UMAP 将 Morgan 指纹降维到 2D，绘制化学空间散点图(共四张)。

    四张图分别按 活性 / 分子量 / LogP / 活性+BBB 着色，从不同角度观察
    化合物在化学空间中的分布及与目标性质的关系。

    参数:
        df: 含 'canonical_smiles'、'active' 列的 DataFrame；可选 'predicted_bbb' 列。
        output_dir: 图片输出目录。
    """
    if not UMAP_AVAILABLE:
        print("UMAP not available. Skipping chemical space visualization.")
        return
    if not RDKIT_AVAILABLE:
        print("RDKit not available. Skipping chemical space visualization.")
        return
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print("Computing Morgan fingerprints...")
    fingerprints = compute_morgan_fingerprints(df['canonical_smiles'].tolist())
    print("Running UMAP dimensionality reduction...")
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        # jaccard 度量适合二值位向量：衡量两分子共有子结构的比例
        metric='jaccard',
        random_state=42,
        n_components=2
    )
    embedding = reducer.fit_transform(fingerprints)
    df['UMAP1'] = embedding[:, 0]
    df['UMAP2'] = embedding[:, 1]
    print("Computing molecular descriptors...")
    desc_df = compute_molecular_descriptors(df['canonical_smiles'].tolist())
    df = pd.concat([df, desc_df], axis=1)
    # ---- 图 1：按活性着色 ----
    print("\n[1/4] Generating activity-colored UMAP...")
    fig, ax = plt.subplots(figsize=(10, 8))
    inactive_mask = df['active'] == 0
    active_mask = df['active'] == 1
    ax.scatter(df[inactive_mask]['UMAP1'], df[inactive_mask]['UMAP2'],
               c='#8C8C8C', s=30, alpha=0.7, label='Inactive',
               edgecolors='white', linewidth=0.5)
    ax.scatter(df[active_mask]['UMAP1'], df[active_mask]['UMAP2'],
               c='#C44E52', s=30, alpha=0.7, label='Active',
               edgecolors='black', linewidth=0.8)
    ax.set_xlabel('UMAP 1', fontsize=12)
    ax.set_ylabel('UMAP 2', fontsize=12)
    ax.set_title('Chemical Space - Activity', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/umap_activity.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/umap_activity.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_dir}/umap_activity.pdf")
    # ---- 图 2：按分子量着色 ----
    if 'MW' in df.columns:
        print("\n[2/4] Generating MW-colored UMAP...")
        fig, ax = plt.subplots(figsize=(10, 8))
        scatter = ax.scatter(df['UMAP1'], df['UMAP2'],
                            c=df['MW'], s=30, alpha=0.7,
                            cmap='viridis', edgecolors='black', linewidth=0.3)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Molecular Weight (Da)', fontsize=11)
        ax.set_xlabel('UMAP 1', fontsize=12)
        ax.set_ylabel('UMAP 2', fontsize=12)
        ax.set_title('Chemical Space - Molecular Weight', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3, linestyle='--')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/umap_mw.pdf", dpi=300, bbox_inches='tight')
        plt.savefig(f"{output_dir}/umap_mw.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: {output_dir}/umap_mw.pdf")
    # ---- 图 3：按 LogP(亲脂性)着色 ----
    if 'LogP' in df.columns:
        print("\n[3/4] Generating LogP-colored UMAP...")
        fig, ax = plt.subplots(figsize=(10, 8))
        scatter = ax.scatter(df['UMAP1'], df['UMAP2'],
                            c=df['LogP'], s=30, alpha=0.7,
                            cmap='RdYlGn', edgecolors='black', linewidth=0.3)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('LogP (Lipophilicity)', fontsize=11)
        ax.set_xlabel('UMAP 1', fontsize=12)
        ax.set_ylabel('UMAP 2', fontsize=12)
        ax.set_title('Chemical Space - Lipophilicity', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3, linestyle='--')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/umap_logp.pdf", dpi=300, bbox_inches='tight')
        plt.savefig(f"{output_dir}/umap_logp.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: {output_dir}/umap_logp.pdf")
    # ---- 图 4：按活性+BBB 双条件联合着色 ----
    if 'predicted_bbb' in df.columns:
        print("\n[4/4] Generating BBB-colored UMAP...")
        fig, ax = plt.subplots(figsize=(10, 8))
        # 默认设为最不利类别，再按条件逐步覆盖更优类别
        df['category'] = 'Inactive & BBB-'
        df.loc[(df['active'] == 1) & (df['predicted_bbb'] < 0.5), 'category'] = 'Active & BBB-'
        df.loc[(df['active'] == 0) & (df['predicted_bbb'] >= 0.5), 'category'] = 'Inactive & BBB+'
        # 治疗帕金森等中枢神经疾病需同时满足活性能透过 BBB，此为最优象限
        df.loc[(df['active'] == 1) & (df['predicted_bbb'] >= 0.5), 'category'] = 'Active & BBB+ ⭐'
        colors = {
            'Inactive & BBB-': '#8C8C8C',
            'Active & BBB-': '#DD8452',
            'Inactive & BBB+': '#4C72B0',
            'Active & BBB+ ⭐': '#C44E52'
        }
        for category, color in colors.items():
            mask = df['category'] == category
            ax.scatter(df[mask]['UMAP1'], df[mask]['UMAP2'],
                      c=color, s=40, alpha=0.7, label=category,
                      edgecolors='black', linewidth=0.5)
        ax.set_xlabel('UMAP 1', fontsize=12)
        ax.set_ylabel('UMAP 2', fontsize=12)
        ax.set_title('Chemical Space - Dual Satisfaction (Activity + BBB)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10, loc='upper right')
        ax.grid(alpha=0.3, linestyle='--')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/umap_dual_satisfaction.pdf", dpi=300, bbox_inches='tight')
        plt.savefig(f"{output_dir}/umap_dual_satisfaction.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: {output_dir}/umap_dual_satisfaction.pdf")
    print("\n✓ UMAP chemical space visualization complete!")
def plot_descriptor_distributions(df, output_dir=str(resolve("results", "figures"))):
    """绘制 6 个理化描述符在活性/非活性两组间的 violin 分布对比。

    参数:
        df: 含 'canonical_smiles'、'active' 列的 DataFrame；若无描述符列则自动计算。
        output_dir: 图片输出目录。
    """
    if not RDKIT_AVAILABLE:
        return
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    # 若 df 中尚未包含描述符列，则现场计算并拼接
    if 'MW' not in df.columns:
        desc_df = compute_molecular_descriptors(df['canonical_smiles'].tolist())
        df = pd.concat([df, desc_df], axis=1)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    descriptors = ['MW', 'LogP', 'TPSA', 'HBA', 'HBD', 'RotBonds']
    titles = ['Molecular Weight', 'LogP', 'TPSA', 'H-Bond Acceptors',
              'H-Bond Donors', 'Rotatable Bonds']
    for i, (desc, title) in enumerate(zip(descriptors, titles)):
        if desc not in df.columns:
            continue
        data_inactive = df[df['active'] == 0][desc].dropna()
        data_active = df[df['active'] == 1][desc].dropna()
        parts = axes[i].violinplot(
            [data_inactive, data_active],
            positions=[0, 1],
            showmeans=True,
            showextrema=True
        )
        for pc in parts['bodies']:
            pc.set_facecolor('#4C72B0')
            pc.set_alpha(0.6)
        axes[i].set_xticks([0, 1])
        axes[i].set_xticklabels(['Inactive', 'Active'])
        axes[i].set_ylabel(desc, fontsize=11)
        axes[i].set_title(title, fontsize=12, fontweight='bold')
        axes[i].grid(alpha=0.3, linestyle='--', axis='y')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/descriptor_distributions.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_dir}/descriptor_distributions.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Descriptor distributions saved to {output_dir}/descriptor_distributions.pdf")
def main():
    """主流程：加载训练集(含 BBB 预测)，生成 UMAP 化学空间图与描述符分布图。"""
    print("=" * 80)
    print("Chemical Space Visualization")
    print("=" * 80)
    print("\nLoading dataset...")
    df_train = pd.read_csv(str(resolve("data", "processed", "asyn_agg_train.csv")))
    # 若已生成 BBB 预测文件，则合并 predicted_bbb 列用于联合着色
    if resolve("data", "processed", "asyn_agg_train_with_bbb.csv").exists():
        print("Loading BBB predictions...")
        df_with_bbb = pd.read_csv(str(resolve("data", "processed", "asyn_agg_train_with_bbb.csv")))
        df_train['predicted_bbb'] = df_with_bbb['predicted_bbb']
    print(f"Dataset size: {len(df_train)}")
    print(f"  Active: {df_train['active'].sum()} ({df_train['active'].mean()*100:.1f}%)")
    print(f"  Inactive: {(df_train['active']==0).sum()}")
    plot_umap_chemical_space(df_train)
    print("\n" + "=" * 80)
    print("Generating descriptor distributions...")
    print("=" * 80)
    plot_descriptor_distributions(df_train)
    print("\n" + "=" * 80)
    print("✓ All visualizations complete!")
    print("=" * 80)
if __name__ == "__main__":
    main()
