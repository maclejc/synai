"""分子图构建模块。

将 SMILES 字符串转换为 PyTorch Geometric (PyG) 的 Data 对象，作为 GNN
模型的输入。每个原子映射为一个节点并附带多维特征（元素/杂化/电荷等），
每条化学键映射为一条边并附带键类型/共轭等特征。
"""
import torch
from torch_geometric.data import Data
from rdkit import Chem
from rdkit.Chem import rdchem
from typing import Optional, List

# 原子元素词表：覆盖药物化学常见元素，末位 "other" 作为兜底类别，
# 用于吸收训练中未见的稀有元素，避免 one_hot 维度错位。
ATOM_TYPES = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg",
    "Na", "Ca", "Fe", "As", "Al", "I", "B", "V", "K", "Tl",
    "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H",
    "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr",
    "Pt", "Hg", "Pb", "other"
]
# 杂化方式词表：与 RDKit Hybridization 枚举的字符串形式对齐
HYBRIDIZATION_TYPES = ["SP", "SP2", "SP3", "SP3D", "SP3D2"]
# 手性词表：覆盖 RDKit ChiralType 的四种取值
CHIRAL_TYPES = ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "CHI_OTHER"]
# 化学键类型词表：RDKit BondType 的四种主类型，足以表达绝大多数有机分子
BOND_TYPES = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]
# 立体化学词表：用于保留双键的 E/Z 构型信息
STEREO_TYPES = ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE"]


def one_hot(value: str, vocab: List[str]) -> List[int]:
    """将离散值编码为 one-hot 向量。

    未知值（不在 vocab 中）会被映射到词表最后一位。这一约定要求词表末位
    必须是"兜底"类别（如 ATOM_TYPES 的 "other"），否则未知值会被错位
    编码为最后一个真实类别，造成数据污染。

    Args:
        value: 待编码的离散值（元素符号、枚举字符串等）。
        vocab: 候选词表，末位需为兜底类别。

    Returns:
        长度等于 len(vocab) 的 0/1 列表，命中位置为 1，其余为 0。
    """
    vec = [0] * len(vocab)
    if value in vocab:
        idx = vocab.index(value)
    else:
        # 未命中词表时映射到末位（兜底类别），保证输出维度恒定
        idx = len(vocab) - 1
    vec[idx] = 1
    return vec


def atom_features(atom: Chem.Atom) -> List[int]:
    """构造单原子的特征向量。

    Args:
        atom: RDKit Atom 对象。

    Returns:
        拼接后的 0/1 整数特征列表，维度由各 one_hot 与二值特征共同决定
        （元素 44 + 杂化 5 + 氢数 5 + 电荷 5 + 环内 1 + 芳香 1 + 手性 4 = 65 维）。
    """
    feats = []
    feats += one_hot(atom.GetSymbol(), ATOM_TYPES)
    feats += one_hot(str(atom.GetHybridization()), HYBRIDIZATION_TYPES)
    feats += one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
    feats += one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])
    # 二值特征：是否在环内 / 是否芳香，捕捉拓扑与电子结构
    feats.append(int(atom.IsInRing()))
    feats.append(int(atom.GetIsAromatic()))
    feats += one_hot(str(atom.GetChiralTag()), CHIRAL_TYPES)
    return feats


def bond_features(bond: Chem.Bond) -> List[int]:
    """构造单条化学键的特征向量。

    Args:
        bond: RDKit Bond 对象。

    Returns:
        拼接后的 0/1 整数特征列表（键类型 4 + 环内 1 + 共轭 1 + 立体 4 = 10 维）。
    """
    feats = []
    feats += one_hot(str(bond.GetBondType()), BOND_TYPES)
    feats.append(int(bond.IsInRing()))
    feats.append(int(bond.GetIsConjugated()))
    feats += one_hot(str(bond.GetStereo()), STEREO_TYPES)
    return feats
def mol_to_graph(
    smiles: str,
    label: Optional[float] = None,
    bbb: Optional[float] = None
) -> Optional[Data]:
    """将单个 SMILES 转换为 PyG Data 图对象。

    Args:
        smiles: 待转换的 SMILES 字符串。
        label: 可选的监督标签（如活性二分类 0/1），写入 Data.y。
        bbb: 可选的 BBB 穿透标签，写入 Data.bbb。

    Returns:
        含节点/边特征及可选标签的 Data 对象；SMILES 解析失败时返回 None。
    """
    mol = Chem.MolFromSmiles(smiles)
    # 非法 SMILES 直接返回 None，由调用方决定跳过或记录
    if mol is None:
        return None
    # 节点特征矩阵：[num_atoms, feature_dim]
    x = torch.tensor(
        [atom_features(atom) for atom in mol.GetAtoms()],
        dtype=torch.float
    )
    edges_src = []
    edges_dst = []
    edge_attrs = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bf = bond_features(bond)
        # 无向图：每条化学键添加双向边 (i→j 与 j→i)，确保 GNN 消息传递时
        # 信息能沿两个方向流动；否则孤立方向的边会导致部分节点收不到邻居消息。
        # 对应地 edge_attrs 也需复制两份，保持边特征与边索引一一对应。
        edges_src += [i, j]
        edges_dst += [j, i]
        edge_attrs += [bf, bf]
    # edge_index 形状 [2, num_edges]，第 0 行为源节点，第 1 行为目标节点
    edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    # 无键分子（如单原子离子）下 edge_attrs 为空，需构造 [0, 10] 占位张量
    # 避免下游拼接时维度不一致；10 与 bond_features 输出维度对齐
    edge_attr = torch.tensor(edge_attrs, dtype=torch.float) if edge_attrs else torch.empty((0, 10))
    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr
    )
    # 标签字段按需附加，缺失时 Data 对象不携带对应属性
    if label is not None:
        data.y = torch.tensor([label], dtype=torch.float)
    if bbb is not None:
        data.bbb = torch.tensor([bbb], dtype=torch.float)
    # 保留原始 SMILES 便于后续可视化与调试追溯
    data.smiles = smiles
    return data


def batch_mol_to_graph(
    smiles_list: List[str],
    labels: Optional[List[float]] = None,
    bbb_labels: Optional[List[float]] = None
) -> List[Data]:
    """批量将 SMILES 列表转换为图对象。

    Args:
        smiles_list: SMILES 字符串列表。
        labels: 与 smiles_list 等长的标签列表，可省略。
        bbb_labels: 与 smiles_list 等长的 BBB 标签列表，可省略。

    Returns:
        成功转换的 Data 对象列表，非法 SMILES 会被静默跳过。
    """
    graphs = []
    for i, smi in enumerate(smiles_list):
        label = labels[i] if labels is not None else None
        bbb = bbb_labels[i] if bbb_labels is not None else None
        graph = mol_to_graph(smi, label, bbb)
        if graph is not None:
            graphs.append(graph)
    return graphs


def get_graph_statistics(data: Data) -> dict:
    """统计单个图对象的节点/边/特征维度等基本信息。

    Args:
        data: PyG Data 对象。

    Returns:
        含 num_nodes/num_edges/node_feature_dim/edge_feature_dim/has_label/
        has_bbb 六个键的字典。
    """
    stats = {
        "num_nodes": data.x.size(0),
        "num_edges": data.edge_index.size(1),
        "node_feature_dim": data.x.size(1),
        "edge_feature_dim": data.edge_attr.size(1) if data.edge_attr.numel() > 0 else 0,
        "has_label": hasattr(data, "y"),
        "has_bbb": hasattr(data, "bbb")
    }
    return stats


if __name__ == "__main__":
    # 本地自测：用一组典型小分子验证图构建结果与特征维度
    test_smiles = [
        "CCO",                              # 乙醇
        "CC(=O)O",                          # 乙酸
        "c1ccccc1",                         # 苯
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"      # 咖啡因
    ]
    print("Testing molecular graph construction...")
    for smi in test_smiles:
        graph = mol_to_graph(smi, label=1.0)
        if graph is not None:
            stats = get_graph_statistics(graph)
            print(f"\nSMILES: {smi}")
            print(f"  Nodes: {stats['num_nodes']}")
            print(f"  Edges: {stats['num_edges']}")
            print(f"  Node features: {stats['node_feature_dim']} dim")
            print(f"  Edge features: {stats['edge_feature_dim']} dim")
