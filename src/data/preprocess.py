"""数据预处理模块。
负责将原始数据（ChEMBL α-Syn 活性数据、B3DB BBB 数据）清洗为可供模型
训练的标准格式，主要步骤包括：
  1. SMILES 标准化（去盐、中和电荷、清理、原子数过滤）。
  2. 重复化合物去重（保留活性最强的一条记录）。
  3. 标签生成（按 pChEMBL 阈值二分类；BBB+/- 二值化）。
  4. 分子描述符计算（MW/LogP/TPSA 等 10 维）。
  5. 数据集划分（分层抽样，保持各子集标签比例一致）。
"""

import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from typing import Optional, Tuple
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.model_selection import train_test_split, StratifiedKFold

# 项目根目录：基于 __file__ 解析，避免依赖运行时 cwd。
# 本文件位于 src/data/preprocess.py，因此 parents[2] 即为项目根目录。
# 这样无论从项目根、src/data/、还是 PyCharm/conda 任意 cwd 运行均能正确定位文件。
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: Optional[str] = None) -> dict:
    """读取全局配置 configs/config.yaml，返回解析后的字典。

    Args:
        config_path: 配置文件路径，默认为项目根目录下的 configs/config.yaml。

    Returns:
        解析后的配置字典。
    """
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def standardize_mol(smiles: str, max_atoms: int = 100, min_atoms: int = 3) -> Optional[str]:
    """SMILES 标准化：去盐 → 中和电荷 → 清理 → 原子数过滤。

    步骤顺序有讲究：必须先去盐再中和电荷，因为盐片段去除后主分子的电荷态
    才稳定；最后做 SanitizeMol 校验价态/芳香性合法性。原子数过滤放在末尾，
    是因为前面步骤可能改变原子数（去盐后变小），此时再判定尺寸才准确。

    Args:
        smiles: 待标准化的 SMILES 字符串
        max_atoms: 允许的最大原子数（与 config.yaml: graph.max_atoms 对齐，默认 100）
        min_atoms: 允许的最小原子数（与 config.yaml: graph.min_atoms 对齐，默认 3）

    Returns:
        标准化后的 canonical SMILES；解析失败或尺寸越界时返回 None。
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        # 1. 移除盐片段（如 NaCl、TFA 等抗衡离子），保留主分子
        remover = rdMolStandardize.FragmentRemover()
        mol = remover.remove(mol)
        # 2. 中和净电荷，避免电荷态差异导致同一分子被视作不同化合物
        uncharger = rdMolStandardize.Uncharger()
        mol = uncharger.uncharge(mol)
        # 3. 清理价态、芳香性等，确保分子结构合法
        Chem.SanitizeMol(mol)
        # 4. 原子数过滤：过大分子计算开销高且罕见，过小分子（如单原子）无意义
        n_atoms = mol.GetNumAtoms()
        if n_atoms > max_atoms or n_atoms < min_atoms:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None

def compute_descriptors(smiles: str) -> dict:
    """计算 10 维分子描述符（MW/LogP/TPSA 等），用于化学空间可视化与 BBB 规则校验。"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    return {
        "MW": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBA": rdMolDescriptors.CalcNumHBA(mol),
        "HBD": rdMolDescriptors.CalcNumHBD(mol),
        "RotBonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "ArRings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "NumAtoms": mol.GetNumAtoms(),
        "NumBonds": mol.GetNumBonds(),
        "NumHeteroatoms": rdMolDescriptors.CalcNumHeteroatoms(mol),
    }
def preprocess_asyn(
    raw_csv: str = str(PROJECT_ROOT / "data" / "raw" / "chembl" / "asyn_raw.csv"),
    output_csv: str = str(PROJECT_ROOT / "data" / "processed" / "asyn_agg.csv"),
    threshold: float = 6.0
) -> pd.DataFrame:
    """α-Syn 聚集抑制数据预处理主流程。

    流程：读取原始 CSV → SMILES 标准化 → 去重 → 按阈值生成 active 标签 →
    计算描述符 → 落盘。

    Args:
        raw_csv: ChEMBL 原始数据路径。
        output_csv: 处理后输出 CSV 路径。
        threshold: 活性二分类阈值（pChEMBL >= threshold 视为 active=1），
            默认 6.0 对应 μM 级活性，是药物化学常用切分点。

    Returns:
        含 canonical_smiles / active / 描述符列的 DataFrame。
    """
    print(f"Processing α-Syn data from {raw_csv}...")
    df = pd.read_csv(raw_csv)
    print(f"Raw data: {len(df)} records")
    print("Standardizing SMILES...")
    df["canonical_smiles"] = df["canonical_smiles"].apply(standardize_mol)
    # 标准化失败（返回 NaN）或缺失 pchembl_value 的样本无法用于监督训练，直接丢弃
    df = df.dropna(subset=["canonical_smiles", "pchembl_value"])
    print(f"After SMILES standardization: {len(df)} compounds")
    print("Removing duplicates...")

    # 按 pchembl_value 降序排序后再去重：同一化合物在 ChEMBL 中常有多条测量记录，
    # 保留活性最强（pChEMBL 最高）的一条更利于阳性样本召回，避免被低活性测量值稀释
    df = df.sort_values("pchembl_value", ascending=False)
    df = df.drop_duplicates(subset=["canonical_smiles"], keep="first")
    print(f"After deduplication: {len(df)} unique compounds")

    # 二分类标签：pChEMBL >= 6.0 视为活性化合物（对应 IC50 ≤ 1 μM）
    df["active"] = (df["pchembl_value"] >= threshold).astype(int)
    n_active = df["active"].sum()
    n_inactive = len(df) - n_active
    print(f"Activity distribution:")
    print(f"  Active (pChEMBL >= {threshold}): {n_active} ({n_active/len(df)*100:.1f}%)")
    print(f"  Inactive: {n_inactive} ({n_inactive/len(df)*100:.1f}%)")
    print("Computing molecular descriptors...")
    desc_df = pd.DataFrame([compute_descriptors(smi) for smi in df["canonical_smiles"]])

    # reset_index 对齐两侧索引，避免 concat 时因索引错位产生 NaN 行
    df = pd.concat([df.reset_index(drop=True), desc_df], axis=1)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Processed data saved → {output_path}")
    return df
def preprocess_bbb(
    raw_tsv: str = str(PROJECT_ROOT / "data" / "raw" / "bbb" / "bbb_raw.tsv"),
    output_csv: str = str(PROJECT_ROOT / "data" / "processed" / "bbb.csv")
) -> pd.DataFrame:
    """BBB 数据预处理：清洗 B3DB 原始 TSV → SMILES 标准化 → 二值化标签 → 计算描述符。"""
    print(f"Processing BBB data from {raw_tsv}...")
    df = pd.read_csv(raw_tsv, sep="\t")
    print(f"Raw data: {len(df)} records")
    # 字段重命名：B3DB 原始列名 → 项目统一列名
    if "SMILES" in df.columns:
        df = df.rename(columns={"SMILES": "smiles"})
    if "BBB+/BBB-" in df.columns:
        df = df.rename(columns={"BBB+/BBB-": "bbb_label"})
    print("Standardizing SMILES...")
    df["canonical_smiles"] = df["smiles"].apply(standardize_mol)
    df = df.dropna(subset=["canonical_smiles"])
    print(f"After SMILES standardization: {len(df)} compounds")
    # 标签二值化：BBB+ → 1（可穿透），BBB- → 0（不可穿透）
    df["bbb"] = (df["bbb_label"] == "BBB+").astype(int)
    n_bbb_plus = df["bbb"].sum()
    print(f"BBB distribution:")
    print(f"  BBB+: {n_bbb_plus} ({n_bbb_plus/len(df)*100:.1f}%)")
    print(f"  BBB-: {len(df) - n_bbb_plus} ({(len(df)-n_bbb_plus)/len(df)*100:.1f}%)")
    print("Computing molecular descriptors...")
    desc_df = pd.DataFrame([compute_descriptors(smi) for smi in df["canonical_smiles"]])
    df = pd.concat([df.reset_index(drop=True), desc_df], axis=1)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Processed data saved → {output_path}")
    return df


def split_dataset(
    data_csv: str = str(PROJECT_ROOT / "data" / "processed" / "asyn_agg.csv"),
    output_dir: str = str(PROJECT_ROOT / "data" / "processed"),
    train_size: float = 0.8,
    val_size: float = 0.1,
    test_size: float = 0.1,
    stratify_column: str = "active",
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """将 α-Syn 数据集划分为训练/验证/测试三份（默认 8:1:1）。

    采用分层抽样（stratify=active 列）：活性数据通常正负样本不均衡，若简单
    随机划分可能导致某个子集正样本过少甚至为空，使模型评估失真。分层抽样
    保证每个子集中 active/inactive 的比例与全量数据一致，是分类任务的必要步骤。

    Args:
        data_csv: 输入 CSV 路径。
        output_dir: 划分结果输出目录。
        train_size: 训练集占比（相对全量）。
        val_size: 验证集占比（相对全量）。
        test_size: 测试集占比（相对全量）。
        stratify_column: 分层依据列名，默认按 active 标签分层。
        random_state: 随机种子，保证划分可复现。

    Returns:
        (train_df, val_df, test_df) 三元组。
    """
    print(f"Splitting dataset from {data_csv}...")
    df = pd.read_csv(data_csv)
    print(f"Total samples: {len(df)}")
    # 先切出 test，再从剩余中切 val：两步划分才能同时控制三个子集的相对比例
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[stratify_column],
        random_state=random_state
    )
    # val 在 train_val 中的占比需换算：val_size / (train_size + val_size)
    val_ratio = val_size / (train_size + val_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio,
        stratify=train_val_df[stratify_column],
        random_state=random_state
    )
    print(f"Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Val:   {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"Test:  {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
    output_dir = Path(output_dir)
    train_df.to_csv(output_dir / "asyn_agg_train.csv", index=False)
    val_df.to_csv(output_dir / "asyn_agg_val.csv", index=False)
    test_df.to_csv(output_dir / "asyn_agg_test.csv", index=False)
    print(f"Splits saved to {output_dir}")
    return train_df, val_df, test_df



def split_bbb_dataset(
    data_csv: str = str(PROJECT_ROOT / "data" / "processed" / "bbb.csv"),
    output_dir: str = str(PROJECT_ROOT / "data" / "processed"),
    train_size: float = 0.8,
    test_size: float = 0.2,
    stratify_column: str = "bbb",
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """按 BBB 标签分层抽样，划分训练集(80%)/测试集(20%)，保持正负样本比例。"""
    print(f"Splitting BBB dataset from {data_csv}...")
    df = pd.read_csv(data_csv)
    print(f"Total samples: {len(df)}")
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[stratify_column],
        random_state=random_state
    )
    print(f"Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Test:  {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
    output_dir = Path(output_dir)
    train_df.to_csv(output_dir / "bbb_train.csv", index=False)
    test_df.to_csv(output_dir / "bbb_test.csv", index=False)
    print(f"Splits saved to {output_dir}")
    return train_df, test_df


def preprocess_all():
    """一键执行全部预处理流程（α-Syn 处理 + 划分；BBB 处理 + 划分）。

    任一关键步骤失败会提前 return，避免后续步骤基于不完整数据继续执行。

    阈值、划分比例与随机种子均从 configs/config.yaml 读取并显式传入各子函数，
    覆盖其默认值；子函数自身仍保留默认参数以便独立调用。

    路径解析：config.yaml 中 data.raw_dir / data.processed_dir 为相对项目根
    的路径（如 "data/raw"），此处统一与 PROJECT_ROOT 拼接为绝对路径后传入，
    保证不受运行时 cwd 影响。
    """
    cfg = load_config()
    seed = cfg["seed"]
    pre = cfg["preprocessing"]
    data_cfg = cfg["data"]
    # 将配置中的相对目录解析为绝对路径，确保任意 cwd 下均可正确定位
    raw_dir = PROJECT_ROOT / data_cfg["raw_dir"]
    processed_dir = PROJECT_ROOT / data_cfg["processed_dir"]
    asyn_raw = str(raw_dir / "chembl" / "asyn_raw.csv")
    bbb_raw = str(raw_dir / "bbb" / "bbb_raw.tsv")
    asyn_processed = str(processed_dir / "asyn_agg.csv")
    bbb_processed = str(processed_dir / "bbb.csv")
    processed_dir_str = str(processed_dir)
    print("=" * 60)
    print("Preprocessing all datasets")
    print(f"Project root: {PROJECT_ROOT}")
    print("=" * 60)
    print("\n[1/4] Processing α-Syn aggregation data")
    try:
        asyn_df = preprocess_asyn(
            raw_csv=asyn_raw,
            output_csv=asyn_processed,
            threshold=pre["activity_threshold"],
        )
        print(f"✓ Processed {len(asyn_df)} α-Syn compounds")
    except Exception as e:
        print(f"✗ α-Syn preprocessing failed: {e}")
        return
    print("\n[2/4] Splitting α-Syn dataset")
    try:
        train_df, val_df, test_df = split_dataset(
            data_csv=asyn_processed,
            output_dir=processed_dir_str,
            train_size=pre["train_split"],
            val_size=pre["val_split"],
            test_size=pre["test_split"],
            random_state=seed,
        )
        print("✓ α-Syn dataset split complete")
    except Exception as e:
        print(f"✗ α-Syn split failed: {e}")
    print("\n[3/4] Processing BBB penetration data")
    try:
        bbb_df = preprocess_bbb(
            raw_tsv=bbb_raw,
            output_csv=bbb_processed,
        )
        print(f"✓ Processed {len(bbb_df)} BBB compounds")
    except Exception as e:
        print(f"✗ BBB preprocessing failed: {e}")
        return
    print("\n[4/4] Splitting BBB dataset")
    try:
        bbb_train, bbb_test = split_bbb_dataset(
            data_csv=bbb_processed,
            output_dir=processed_dir_str,
            random_state=seed,
        )
        print("✓ BBB dataset split complete")
    except Exception as e:
        print(f"✗ BBB split failed: {e}")
    print("\n" + "=" * 60)
    print("Preprocessing complete!")
    print("=" * 60)
if __name__ == "__main__":
    preprocess_all()
