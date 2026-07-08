"""
α- 突触核蛋白聚集抑制剂筛选系统智能筛选系统
交互式 Streamlit 仪表盘

Run: cc
"""
import streamlit as st
import numpy as np
import pandas as pd
import torch
import yaml
from pathlib import Path
import sys
from io import StringIO
import base64

# 添加项目路径到系统路径
sys.path.insert(0, str(Path(__file__).parent))

from src.inference import (
    load_baseline, load_multimodal, load_bbb, load_joint,
    GNNBackbone, OldMultiModalASynPredictor, OldBBBPredictor,
)
from src.data.graph_builder import mol_to_graph
from src.kinetics.models.phase_classifier import PhaseClassifier
from src.utils.paths import resolve
from src.models.cgan import CGANGenerator, fingerprint_to_smiles
from torch_geometric.data import Batch
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
# ── 页面配置 ──────────────────────────────────────────────────
st.set_page_config(
    page_title="α-Synuclein 抑制剂智能筛选系统",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── 全局 CSS 主题 (美化) ────────────────────────────────────────
st.markdown("""
<style>
/* ===== 字体与全局 ===== */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
/* ===== 渐变主标题 banner ===== */
.hero-banner {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 24px 32px;
    border-radius: 16px;
    color: white;
    margin-bottom: 24px;
    box-shadow: 0 8px 24px rgba(102, 126, 234, 0.25);
}
.hero-banner h1 { color: white !important; margin: 0; font-size: 28px; font-weight: 700; }
.hero-banner p  { color: rgba(255,255,255,0.92); margin: 6px 0 0 0; font-size: 14px; }
/* ===== 侧边栏品牌头 ===== */
.sidebar-brand {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 18px 16px;
    border-radius: 12px;
    color: white;
    text-align: center;
    margin-bottom: 16px;
    box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
}
.sidebar-brand .emoji { font-size: 36px; }
.sidebar-brand .title  { font-size: 15px; font-weight: 600; margin-top: 6px; }
.sidebar-brand .subtitle { font-size: 11px; opacity: 0.85; margin-top: 2px; }
/* ===== 模型状态卡片 ===== */
.model-status-card {
    background: linear-gradient(135deg, #f5f7fa 0%, #e8ecf3 100%);
    border-left: 4px solid #667eea;
    padding: 12px 14px;
    border-radius: 8px;
    margin: 8px 0;
    font-size: 13px;
}
.model-status-card b { color: #667eea; }
/* ===== 创新点彩色徽章 ===== */
.innovation-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 11px;
    font-weight: 600;
    margin-right: 6px;
    color: white;
}
.badge-blue   { background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%); }
.badge-orange { background: linear-gradient(90deg, #fa709a 0%, #fee140 100%); }
.badge-green  { background: linear-gradient(90deg, #43e97b 0%, #38f9d7 100%); }
.badge-purple { background: linear-gradient(90deg, #a18cd1 0%, #fbc2eb 100%); }
/* ===== Tab 样式增强 ===== */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background-color: #f0f2f6;
    padding: 4px;
    border-radius: 10px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important;
}
/* ===== 按钮渐变 ===== */
.stButton > button {
    border-radius: 8px;
    font-weight: 500;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(0,0,0,0.1);
}
/* ===== 指标卡片优化 ===== */
[data-testid="stMetricValue"] { font-size: 22px; font-weight: 700; }
[data-testid="stMetricDelta"] { font-size: 12px; }
/* ===== 分割线 ===== */
hr { border-color: #e0e4ec !important; }
/* ===== 子区域标题 ===== */
.section-title {
    font-size: 17px;
    font-weight: 600;
    color: #2C3E50;
    margin: 12px 0 8px 0;
    padding-left: 10px;
    border-left: 4px solid #667eea;
}
/* ===== 紧凑 section (小间距) ===== */
.section-title.compact {
    font-size: 14px;
    margin: 6px 0 4px 0;
    padding-left: 8px;
    border-left-width: 3px;
}
/* ===== 属性 pill (单行紧凑) ===== */
.prop-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 4px 0 8px 0;
}
.prop-pill {
    background: linear-gradient(135deg, #f5f7fa 0%, #e8ecf3 100%);
    border: 1px solid #d0d6e2;
    border-radius: 14px;
    padding: 3px 10px;
    font-size: 11px;
    color: #2C3E50;
    white-space: nowrap;
}
.prop-pill b {
    color: #667eea;
    margin-right: 4px;
}
/* ===== 信息卡 (左侧加厚用) ===== */
.info-card {
    background: linear-gradient(135deg, #eef2ff 0%, #dbeafe 100%);
    border-left: 4px solid #4facfe;
    padding: 10px 12px;
    border-radius: 8px;
    margin: 8px 0;
    font-size: 12px;
    line-height: 1.6;
    color: #1e3a5f;
}
.info-card b { color: #1e40af; }
.tip-card {
    background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
    border-left: 4px solid #f59e0b;
    padding: 10px 12px;
    border-radius: 8px;
    margin: 8px 0;
    font-size: 12px;
    line-height: 1.6;
    color: #78350f;
}
.tip-card b { color: #92400e; }
</style>
""", unsafe_allow_html=True)

# ── 加载配置 ───────────────────────────────────────────────────
@st.cache_resource
def load_config():
    with open("configs/config.yaml", encoding='utf-8') as f:
        return yaml.safe_load(f)

config = load_config()

# ── 模型加载 ─────────────────────────────────────────────────
@st.cache_resource
def load_baseline_model():
    return load_baseline()

# ── 多模态模型加载 ─────────────────────────────────────────────────
@st.cache_resource
def load_multimodal_model():
    return load_multimodal()

# ── 加载BBB模型 ───────────────────────────────────────────────────
@st.cache_resource
def load_bbb_model():
    return load_bbb()

# ── 加载联合模型 ─────────────────────────────────────────────────
@st.cache_resource
def load_joint_model():
    return load_joint()

# ── 加载聚集动力学相分类器 (创新点二) ───────────────────────────────
@st.cache_resource
def load_phase_classifier():
    """加载 PhaseClassifier (S 型曲线 → 相位分类)，用于展示聚集动力学相态轨迹。

    输入: 实验条件 [asyn_uM, dmps_uM, ratio, time_h] (均归一化)
    输出: (logits[3], t_pred[2]) → 相位 (lag/growth/plateau) + 相变时间点
    """
    ckpt_path = Path(str(resolve("results", "checkpoints", "kinetics", "phase_classifier_best.pt")))
    if not ckpt_path.exists():
        return None, None, None
    kin_cfg = config["kinetics"]
    model = PhaseClassifier(
        hidden=kin_cfg["model"]["hidden_dim"],
        dropout=kin_cfg["model"]["dropout"],
    )
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    # 兼容多种指标键 (旧版本存的是 f1, 新版本统一为 metric_value)
    metric = ckpt.get("metric_value", ckpt.get("f1", ckpt.get("best_acc", None)))
    return model, metric, kin_cfg

# ── 相位轨迹预测函数 ─────────────────────────────────────────────────
def predict_phase_trajectory(asyn_uM, dmps_uM, ratio, time_points, model, norm_cfg):
    """预测给定实验条件下, α-syn 聚集相态随时间的演变轨迹。

    参数:
        asyn_uM   - α-synuclein 浓度 (μM)
        dmps_uM   - DMPS / 抑制剂浓度 (μM)
        ratio     - 浓度比 (dmps / asyn)
        time_points - 1D array-like, 观测时间点 (小时)
        model     - 已加载的 PhaseClassifier
        norm_cfg  - config.yaml:kinetics.normalization 段

    返回:
        phase_ids - (N,) 每个时间点的预测相 (0=lag, 1=growth, 2=plateau)
        probs     - (N, 3) 三类的 softmax 概率
        t_lag_h, t_plat_h - 预测的相变时间 (小时, 来自回归头)
    """
    norm = {
        "asyn_max":  norm_cfg["asyn_max_uM"],
        "dmps_max":  norm_cfg["dmps_max_uM"],
        "ratio_max": norm_cfg["ratio_max"],
        "time_max":  norm_cfg["time_max_hours"],
    }
    feats = torch.tensor(
        [[
            asyn_uM / norm["asyn_max"],
            dmps_uM / norm["dmps_max"],
            ratio    / norm["ratio_max"],
            t        / norm["time_max"],
        ] for t in time_points],
        dtype=torch.float32,
    )
    with torch.no_grad():
        logits, t_pred = model(feats)
        probs = torch.softmax(logits, dim=-1).numpy()
        phase_ids = logits.argmax(dim=-1).numpy()
        t_pred = t_pred.numpy()  # (N, 2) 归一化值

    # 相变时间点: 回归头输出 (归一化 t_lag, t_plat), 还原到小时
    t_lag_h  = t_pred[:, 0] * norm["time_max"]
    t_plat_h = t_pred[:, 1] * norm["time_max"]
    return phase_ids, probs, t_lag_h, t_plat_h

# ── 推理辅助函数 ─────────────────────────────────────────────
def smiles_to_graph(smiles):
    """将 SMILES 字符串转换为 PyG Data 对象。"""
    return mol_to_graph(smiles)

# ── 加载 CGAN 生成器 (创新点三) ───────────────────────────────────
@st.cache_resource
def load_cgan_generator():
    """加载训练好的 CGAN 生成器 checkpoint。

    返回 (generator, ckpt_info) 或 (None, None)。
    """
    ckpt_dir = resolve("results", "checkpoints")
    candidates = sorted(ckpt_dir.glob("cgan_generator_epoch*.pt"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        return None, None
    ckpt_path = candidates[0]
    gen_cfg = config["cgan"]
    generator = CGANGenerator(
        latent_dim=gen_cfg["latent_dim"],
        condition_dim=gen_cfg["condition_dim"],
        output_dim=gen_cfg["fingerprint_dim"],
        hidden_dims=gen_cfg["generator_hidden"],
    )
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    generator.load_state_dict(ckpt["model_state_dict"])
    generator.eval()
    ckpt_info = {
        "epoch": ckpt.get("epoch", "?"),
        "g_loss": ckpt.get("metric_value", "?"),
        "filename": ckpt_path.name,
    }
    return generator, ckpt_info

# ── CGAN 分子生成函数 ─────────────────────────────────────────────
@st.cache_data
def load_reference_smiles():
    """加载训练集 SMILES 作为 fingerprint_to_smiles 的参考库。"""
    df = pd.read_csv(str(resolve("data", "processed", "asyn_agg_train.csv")))
    return df["canonical_smiles"].dropna().tolist()

def generate_molecules(generator, target_activity, target_bbb, n_molecules, ref_smiles):
    """用 CGAN 生成器在指定条件下生成分子, 通过 Tanimoto 检索回真实 SMILES。

    Args:
        generator: CGANGenerator (已 eval)
        target_activity: 0.0-1.0, 目标活性
        target_bbb: 0.0-1.0, 目标 BBB 穿透性
        n_molecules: 生成数量
        ref_smiles: 参考真实 SMILES 列表

    Returns:
        list of (smiles, tanimoto_score) 的列表
    """
    z = torch.randn(n_molecules, config["cgan"]["latent_dim"])
    condition = torch.tensor([[target_activity, target_bbb]] * n_molecules,
                             dtype=torch.float32)
    with torch.no_grad():
        fake_fp = generator(z, condition)   # [n, 2048]
    # 检索回 Top-K 真实 SMILES
    results = []
    for i in range(n_molecules):
        top_k = fingerprint_to_smiles(fake_fp[i], ref_smiles, k=3)
        results.append(top_k)
    return results

def predict_single(smiles, model, bbb_model=None, device="cpu"):
    """对单个 SMILES 字符串进行预测。

    返回 result 中新增 'attn_weights' 字段 (shape [3, 3], 仅多模态模型有)。
    """
    graph = smiles_to_graph(smiles)
    if graph is None:
        return None, "Invalid SMILES"

    from torch_geometric.data import Batch
    batch = Batch.from_data_list([graph])

    with torch.no_grad():
        output = model(batch)
        # 多模态模型 forward 返回 (pred, attn) 元组，单模态 Baseline 直接返回 pred
        # 用输出类型判断比 isinstance 更鲁棒（避免 Streamlit 重载模块导致类身份不一致）
        if isinstance(output, tuple):
            activity = output[0].item()
            attn_weights = output[1].cpu().numpy()   # [B, 3, 3] 或 [3, 3]
            if attn_weights.ndim == 3:
                attn_weights = attn_weights[0]        # 取 batch 中第一个 → [3, 3]
        else:
            activity = output.item()
            attn_weights = None                       # Baseline 无注意力权重

        bbb_score = None
        if bbb_model is not None:
            bbb_cls, bbb_reg = bbb_model(batch)
            bbb_score = bbb_cls.item()

    result = {
        "activity": activity,
        "is_active": activity >= 0.5,
        "bbb_score": bbb_score,
        "bbb_pass": bbb_score >= 0.5 if bbb_score is not None else None,
        "dual_satisfied": (activity >= 0.5 and bbb_score >= 0.5) if bbb_score is not None else None,
        "mol": Chem.MolFromSmiles(smiles),
        "attn_weights": attn_weights,   # 创新点一: 跨模态注意力矩阵 [3, 3] 或 None
    }
    return result, None

# ── 批量推理函数 ─────────────────────────────────────────────
def predict_batch(smiles_list, model, bbb_model=None, device="cpu"):
    """Run prediction on a list of SMILES."""
    results = []
    for smi in smiles_list:
        res, err = predict_single(smi, model, bbb_model, device)
        if err:
            results.append({"SMILES": smi, "error": err})
        else:
            results.append({
                "SMILES": smi,
                "Activity_Score": round(res["activity"], 4),
                "Active": "✓ Active" if res["is_active"] else "✗ Inactive",
                "BBB_Score": round(res["bbb_score"], 4) if res["bbb_score"] else "N/A",
                "BBB_Pass": "✓ Pass" if res["bbb_pass"] else ("✗ Fail" if res["bbb_pass"] is not None else "N/A"),
                "Dual_Satisfied": "⭐⭐" if res["dual_satisfied"] else ("✗" if res["dual_satisfied"] is not None else "N/A"),
            })
    return results

# ── 绘制分子 ─────────────────────────────────────────────────
def draw_mol(smiles, highlight=None):
    """Draw molecule with RDKit."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Draw.MolToImage(mol, size=(300, 200), highlightAtoms=highlight)

# ── 计算分子属性 ─────────────────────────────────────────────────
def compute_props(smiles):
    """计算分子属性。"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    return {
        "MW": round(Descriptors.MolWt(mol), 1),
        "LogP": round(Descriptors.MolLogP(mol), 2),
        "HBA": Descriptors.NumHAcceptors(mol),
        "HBD": Descriptors.NumHDonors(mol),
        "TPSA": round(Descriptors.TPSA(mol), 1),
        "RotBonds": Descriptors.NumRotatableBonds(mol),
        "Rings": Descriptors.RingCount(mol),
        "HeavyAtoms": mol.GetNumHeavyAtoms(),
    }

# ── 化学空间可视化 ────────────────────────────────────────────
def simple_fingerprint(smiles):
    """生成简单的分子指纹。"""
    return np.array([
        len(smiles), smiles.count('C'), smiles.count('N'),
        smiles.count('O'), smiles.count('S'), smiles.count('F'),
        smiles.count('Cl'), smiles.count('Br'), smiles.count('='),
        smiles.count('c'), smiles.count('('), smiles.count('@'),
    ], dtype=float)

@st.cache_data
def compute_chemical_space():
    """计算训练集的化学空间 PCA。"""
    df = pd.read_csv("data/processed/asyn_agg_train.csv")
    fps = np.array([simple_fingerprint(s) for s in df["canonical_smiles"]])
    scaler = StandardScaler()
    fps_scaled = scaler.fit_transform(fps)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(fps_scaled)
    df["PC1"] = coords[:, 0]
    df["PC2"] = coords[:, 1]
    return df, pca

# ── Session State 回调 (模块级, 跨 Tab 复用) ──────────────────
def _set_cgan_pred_idx(idx: int) -> None:
    """CGAN「预测 #N 活性」按钮回调: 记录被点击的分子索引, 清除旧结果。"""
    st.session_state["cgan_pred_idx"] = idx
    for k in list(st.session_state.keys()):
        if k.startswith("cgan_pred_result_"):
            del st.session_state[k]

def _load_to_tab1(i: int, best_smiles: str) -> None:
    """CGAN「加载到 Single Molecule Tab」按钮回调: 用 on_click 安全改 widget state。"""
    pred_key = f"cgan_pred_result_{i}"
    pred_data = st.session_state.get(pred_key, {})
    gr = pred_data.get("result")
    if gr is None:
        return
    st.session_state["result"] = gr
    st.session_state["smiles"] = best_smiles
    # smiles_input 已被 widget (key="smiles_input") 锁定, 必须用 callback 在 rerun 前改
    st.session_state["smiles_input"] = best_smiles
    st.session_state["_tab1_loaded_msg"] = (
        f"✅ 已加载 #{i+1} 到 Single Molecule Tab！"
        "点击顶部「🔬 Single Molecule」查看完整结果。"
    )

# ── UI ─────────────────────────────────────────────────────────────
# 主标题 (渐变 banner)
st.markdown("""
<div class="hero-banner">
  <h1>🧬 α-Synuclein 聚集抑制剂智能筛选系统</h1>
  <p>帕金森病 AI 药物发现平台 · 多模态图神经网络 + 血脑屏障协同优化</p>
</div>
""", unsafe_allow_html=True)

# 创新点彩色徽章
st.markdown(
    '<span class="innovation-badge badge-blue">🔬 创新点一 · 多模态融合</span>'
    '<span class="innovation-badge badge-orange">🧪 创新点二 · 聚集动力学</span>'
    '<span class="innovation-badge badge-green">🧠 创新点三 · BBB 联合优化</span>',
    unsafe_allow_html=True,
)

# ── 侧边栏 ────────────────────────────────────────────────────────
with st.sidebar:
    # 品牌头
    st.markdown("""
    <div class="sidebar-brand">
      <div class="emoji">🧬</div>
      <div class="title">α-Syn 抑制剂筛选</div>
      <div class="subtitle">AI Drug Discovery Platform</div>
    </div>
    """, unsafe_allow_html=True)


    st.markdown('<div class="section-title">⚙️ 模型选择</div>', unsafe_allow_html=True)

    model_choice = st.selectbox(
        "活性预测模型",
        ["Multi-Modal + BBB (Best ⭐)", "Multi-Modal", "Baseline"],
        help="Multi-Modal+BBB = AUROC 0.8829 | Multi-Modal = AUROC 0.8660 | Baseline = AUROC 0.9500"
    )

    use_bbb = st.checkbox("启用 BBB 预测", value=True,
                          help="BBB 预测器 AUROC = 0.952")

    st.divider()

    st.markdown('<div class="section-title">📊 性能参考</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="model-status-card">
      <b>Baseline</b><br/>AUROC 0.950 · AUPRC 0.965
    </div>
    <div class="model-status-card">
      <b>Multi-Modal</b><br/>AUROC 0.866 · AUPRC 0.899
    </div>
    <div class="model-status-card">
      <b>⭐ MM + BBB</b><br/>AUROC 0.883 · AUPRC 0.907 · Dual-Sat 33.3%
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.caption(f"💻 Device: `{config['device']}` &nbsp;|&nbsp; 🎲 Seed: `{config['seed']}`")

# ── Load models ────────────────────────────────────────────────────
with st.spinner("Loading models..."):
    if model_choice == "Baseline":
        model, metric = load_baseline_model()
    elif model_choice == "Multi-Modal":
        model, metric = load_multimodal_model()
    else:
        model, metric = load_joint_model()

    bbb_model = None
    if use_bbb:
        bbb_model, bbb_metric = load_bbb_model()

    # 聚集动力学相分类器 (创新点二) - 独立加载, 不参与侧边栏模型选择
    phase_model, phase_metric, kin_cfg = load_phase_classifier()

st.markdown(f"""
<div class="model-status-card" style="border-left-color: #43e97b;">
  <b>✅ 模型加载完成</b><br/>
  🔬 活性 AUROC: <code>{metric:.4f}</code>
  {f"&nbsp;·&nbsp; 🧠 BBB AUROC: <code>{bbb_metric:.4f}</code>" if bbb_model else ""}
  {f"&nbsp;·&nbsp; 🧪 Phase Accuracy: <code>{phase_metric:.4f}</code>" if phase_metric else ""}
</div>
""", unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔬 Single Molecule", "📋 Batch Screening", "🗺️ Chemical Space", "🎨 CGAN Generator", "📖 About"
])

# ── TAB 1: Single Molecule ─────────────────────────────────────────
with tab1:
    # ── 上: 输入区 (用容器限制最大宽度, 居中感) ──
    input_col, _ = st.columns([3, 1])
    with input_col:
        st.markdown('<div class="section-title">✍️ 输入 SMILES</div>', unsafe_allow_html=True)
        default_smiles = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"  # Caffeine

        # 初始化 session_state (首次加载时设置默认值)
        if "smiles_input" not in st.session_state:
            st.session_state["smiles_input"] = default_smiles

        # 文本输入 (key 让 widget 自动与 session_state 同步, 不要传 value)
        smiles_input = st.text_input(
            "SMILES string",
            key="smiles_input",
            placeholder="e.g., CC(=O)Oc1ccccc1C(=O)O",
            help="Enter a valid SMILES string for a small molecule",
        )

        # Example buttons: 用 on_click 回调更新 session_state (避免 widget key lock 异常)
        st.caption("🎯 Try examples (点击切换):")
        examples = {
            "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
            "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
            "Ibuprofen": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "Dopamine": "NCCc1ccc(O)c(O)c1",
            "Resveratrol": "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1",
        }

        def _set_smiles(smi: str) -> None:
            """Example 按钮回调: 在 rerun 之前安全更新 widget session_state。"""
            st.session_state["smiles_input"] = smi

        cols = st.columns(len(examples))
        for i, (name, smi) in enumerate(examples.items()):
            with cols[i]:
                st.button(
                    name,
                    key=f"ex_{name}",
                    on_click=_set_smiles,
                    args=(smi,),
                    use_container_width=True,
                )

        if st.button("🔍 Predict", type="primary", use_container_width=True):
            current_smiles = st.session_state["smiles_input"].strip()
            if current_smiles:
                with st.spinner("Running prediction..."):
                    result, error = predict_single(current_smiles, model, bbb_model)
                    if error:
                        st.error(f"Error: {error}")
                    else:
                        st.session_state["result"] = result
                        st.session_state["smiles"] = current_smiles

    # 全宽分割线, 视觉分隔输入区与结果区
    st.markdown(
        '<hr style="margin: 24px 0 16px 0; border: 0; '
        'border-top: 2px dashed #c0c8d4;" />',
        unsafe_allow_html=True,
    )

    # ── 下: 结果区 (全宽) ──
    st.markdown('<div class="section-title">📊 预测结果</div>', unsafe_allow_html=True)
    if "result" in st.session_state:
        result = st.session_state["result"]
        smiles = st.session_state["smiles"]
        act = result["activity"]

        # ── 第一行: [左: 分子图 + 活性/BBB + Dual] | [右: 分子属性] ──
        sub_row1_l, sub_row1_r = st.columns([1, 1], gap="medium")

        with sub_row1_l:
            # 分子结构
            img = draw_mol(smiles)
            if img:
                st.image(img, caption=smiles, use_container_width=False)

            # 活性卡
            act_emoji = "🟢" if act >= 0.5 else "🔴"
            st.markdown(f"**{act_emoji} 活性分数 (Activity):** **`{act:.4f}`**")

            col_a, col_b = st.columns(2)
            with col_a:
                with st.container(border=True):
                    st.metric("🎯 Activity", f"{act:.4f}",
                              delta="Active ✓" if result["is_active"] else "Inactive ✗")
                    st.progress(float(act), text=f"Activity: {act:.1%}")
            if result["bbb_score"] is not None:
                with col_b:
                    bbb = result["bbb_score"]
                    bbb_emoji = "🟢" if bbb >= 0.5 else "🔴"
                    with st.container(border=True):
                        st.metric(f"{bbb_emoji} BBB", f"{bbb:.4f}",
                                  delta="Pass ✓" if result["bbb_pass"] else "Fail ✗")
                        st.progress(float(bbb), text=f"BBB: {bbb:.1%}")

            # Dual 满足
            if result["dual_satisfied"] is not None:
                if result["dual_satisfied"]:
                    st.markdown("""
                    <div class="model-status-card" style="border-left-color: #43e97b; background: linear-gradient(135deg, #e0f9e7 0%, #d4f5e0 100%);">
                      <b>⭐⭐ Dual-Satisfied!</b> 活性≥0.5 且 BBB+ 透过
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="model-status-card" style="border-left-color: #fa709a; background: linear-gradient(135deg, #fff0f5 0%, #fff5e1 100%);">
                      <b>⚠️ Not Dual-Satisfied</b><br/>需 Activity ≥ 0.5 <b>且</b> BBB ≥ 0.5
                    </div>
                    """, unsafe_allow_html=True)

        with sub_row1_r:
            st.markdown('<div class="section-title compact">🧬 分子属性</div>', unsafe_allow_html=True)
            props = compute_props(smiles)
            if props:
                # 8 个属性 → 1 行 pill (flexbox 换行)
                pills_html = '<div class="prop-pills">'
                for k, v in props.items():
                    pills_html += f'<span class="prop-pill"><b>{k}</b>{v}</span>'
                pills_html += '</div>'
                st.markdown(pills_html, unsafe_allow_html=True)

        st.divider()

        # ── 第二行: [左: Cross-Modal Attention] | [右: Phase Prediction] ──
        sub_row2_l, sub_row2_r = st.columns([1, 1], gap="medium")

        with sub_row2_l:
            attn = result.get("attn_weights")
            if attn is not None:
                st.markdown('<div class="section-title compact">🔍 Cross-Modal Attention <span class="innovation-badge badge-blue">创新点一</span></div>', unsafe_allow_html=True)
                st.caption(
                    "4-head Cross-Modal Attention 权重矩阵。行=Query 模态, 列=Key 模态。"
                )
                modality_names = ["Sequence\n(ESM-2)", "Conformation\n(AlphaFold2)", "Physicochemical"]
                fig_attn, ax_attn = plt.subplots(figsize=(3.8, 3.0))
                im = ax_attn.imshow(attn, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
                ax_attn.set_xticks(range(3))
                ax_attn.set_yticks(range(3))
                ax_attn.set_xticklabels(modality_names, fontsize=7)
                ax_attn.set_yticklabels(modality_names, fontsize=7)
                for ii in range(3):
                    for jj in range(3):
                        ax_attn.text(jj, ii, f"{attn[ii, jj]:.2f}",
                                     ha="center", va="center", fontsize=9,
                                     color="white" if attn[ii, jj] > 0.5 else "black")
                ax_attn.set_title("Attention Weights (4-head avg)", fontsize=9, fontweight="bold")
                plt.colorbar(im, ax=ax_attn, fraction=0.046, pad=0.04)
                plt.tight_layout()
                st.pyplot(fig_attn)

                row_sums = attn.sum(axis=1)
                col_sums = attn.sum(axis=0)
                st.markdown("**模态重要性**")
                mc1, mc2 = st.columns(2)
                with mc1:
                    st.caption("Query (关注他人)")
                    for idx, name in enumerate(["Seq", "Conf", "Phys"]):
                        st.metric(name, f"{row_sums[idx]:.2f}")
                with mc2:
                    st.caption("Key (被关注)")
                    for idx, name in enumerate(["Seq", "Conf", "Phys"]):
                        st.metric(name, f"{col_sums[idx]:.2f}")
            elif model_choice not in ["Baseline"]:
                st.markdown('<div class="section-title compact">🔍 Cross-Modal Attention <span class="innovation-badge badge-blue">创新点一</span></div>', unsafe_allow_html=True)
                st.info("ℹ️ 当前模型未返回 Attention (切换到 Multi-Modal 或 MM+BBB)。")

        with sub_row2_r:
            if phase_model is not None and kin_cfg is not None:
                st.markdown('<div class="section-title compact">🧪 聚集动力学相位 <span class="innovation-badge badge-orange">创新点二</span></div>', unsafe_allow_html=True)
                st.caption("预测 α-syn 聚集相态 (Lag/Growth/Plateau) 随时间演变。")

                # 实验条件输入 (3 个 slider)
                col_cond1, col_cond2, col_cond3 = st.columns(3)
                with col_cond1:
                    asyn_uM = st.slider(
                        "α-syn (μM)", 5, 40, 40,
                        key="phase_asyn", help="典型实验: 5 / 20 / 40 μM",
                    )
                with col_cond2:
                    dmps_uM = st.slider(
                        "DMPS (μM)", 0, 500, 200,
                        key="phase_dmps", help="DMPS 是 α-syn 聚集的脂质抑制剂",
                    )
                with col_cond3:
                    obs_time = st.slider(
                        "时间 (h)", 0, 216, 72,
                        key="phase_time", help="总观测窗口 0–216 小时",
                    )

                ratio = dmps_uM / max(asyn_uM, 1e-3)
                time_points = np.linspace(0, 216, 217)

                phase_ids, probs, t_lag_arr, t_plat_arr = predict_phase_trajectory(
                    asyn_uM, dmps_uM, ratio, time_points, phase_model, kin_cfg["normalization"]
                )

                cur_idx = int(min(obs_time, 216))
                cur_phase = int(phase_ids[cur_idx])
                cur_prob  = float(probs[cur_idx, cur_phase])

                phase_meta = [
                    ("⏳", "Lag (延滞期)",     "#3498DB"),
                    ("📈", "Growth (增长期)",  "#E67E22"),
                    ("⚖️", "Plateau (平台期)", "#27AE60"),
                ]
                emoji, name, color = phase_meta[cur_phase]
                st.markdown(
                    f"**{emoji} 当前相: {name}** "
                    f"<span style='color:{color}'>●</span>",
                    unsafe_allow_html=True,
                )
                st.progress(cur_prob, text=f"置信度: {cur_prob:.1%}")

                pc1, pc2, pc3 = st.columns(3)
                pc1.metric("⏳ Lag",     f"{probs[cur_idx, 0]:.1%}")
                pc2.metric("📈 Growth",  f"{probs[cur_idx, 1]:.1%}")
                pc3.metric("⚖️ Plateau", f"{probs[cur_idx, 2]:.1%}")

                t_lag_pred  = float(t_lag_arr[cur_idx])
                t_plat_pred = float(t_plat_arr[cur_idx])
                st.markdown(
                    f"`t_lag = {t_lag_pred:.1f} h` · "
                    f"`t_plateau = {t_plat_pred:.1f} h`"
                )

                # 相态轨迹图 (更紧凑)
                fig, ax = plt.subplots(figsize=(4.8, 2.2))
                ax.fill_between(time_points, -0.5, 0.5, color="#3498DB", alpha=0.08)
                ax.fill_between(time_points,  0.5, 1.5, color="#E67E22", alpha=0.08)
                ax.fill_between(time_points,  1.5, 2.5, color="#27AE60", alpha=0.08)
                ax.step(time_points, phase_ids, where="post",
                        color="#2C3E50", linewidth=1.6, label="预测相态")
                ax.axvline(t_lag_pred,  color="#E67E22", linestyle=":", alpha=0.7,
                           label=f"t_lag ≈ {t_lag_pred:.1f}h")
                ax.axvline(t_plat_pred, color="#27AE60", linestyle=":", alpha=0.7,
                           label=f"t_plat ≈ {t_plat_pred:.1f}h")
                ax.axvline(obs_time, color="red", linestyle="--", alpha=0.7,
                           label=f"现在 = {obs_time}h")
                ax.scatter([obs_time], [cur_phase], color=color, s=50,
                           zorder=5, edgecolors="black", linewidths=0.8)
                ax.set_xlabel("Time (h)", fontsize=8)
                ax.set_ylabel("Phase", fontsize=8)
                ax.set_yticks([0, 1, 2])
                ax.set_yticklabels(["Lag", "Growth", "Plateau"], fontsize=7)
                ax.set_ylim(-0.4, 2.4)
                ax.set_xlim(0, 216)
                ax.set_title("聚集相态轨迹", fontsize=9, fontweight="bold")
                ax.legend(loc="upper left", fontsize=7, ncol=2)
                ax.grid(alpha=0.25, linestyle="--")
                plt.tight_layout()
                st.pyplot(fig)

                # 与筛选系统联动
                is_active = result.get("is_active", False)
                activity  = result.get("activity", 0.0)
                if is_active:
                    st.success(
                        f"✅ **抑制剂** (活性 {activity:.2f})。"
                        f"预测 Lag 结束 **{t_lag_pred:.1f} h**, "
                        f"Plateau 起始 **{t_plat_pred:.1f} h**。"
                    )
                else:
                    st.info(
                        f"ℹ️ **非抑制剂** (活性 {activity:.2f} < 0.5)。"
                        f"建议提高 DMPS (ratio={ratio:.2f}) 或换分子。"
                    )
            else:
                st.markdown('<div class="section-title compact">🧪 聚集动力学相位 <span class="innovation-badge badge-orange">创新点二</span></div>', unsafe_allow_html=True)
                st.info("ℹ️ PhaseClassifier 未加载。")

# ── TAB 2: Batch Screening ─────────────────────────────────────────
with tab2:
    st.subheader("Batch Virtual Screening")

    uploaded = st.file_uploader(
        "Upload CSV with SMILES column", type=["csv"],
        help="CSV file must contain a 'SMILES' or 'smiles' column"
    )

    text_input = st.text_area(
        "Or paste SMILES (one per line)",
        placeholder="CC(=O)Oc1ccccc1C(=O)O\nCN1C=NC2=C1C(=O)N(C(=O)N2C)C\n...",
        height=120
    )

    if st.button("🚀 Run Batch Screening", type="primary", use_container_width=True):
        smiles_list = []

        if uploaded:
            df_up = pd.read_csv(uploaded)
            smi_col = next((c for c in df_up.columns if c.lower() == "smiles"), None)
            if smi_col:
                smiles_list = df_up[smi_col].dropna().tolist()
            else:
                st.error("No 'SMILES' column found in CSV")

        if text_input.strip():
            smiles_list.extend([s.strip() for s in text_input.split("\n") if s.strip()])

        if smiles_list:
            with st.spinner(f"Screening {len(smiles_list)} molecules..."):
                results = predict_batch(smiles_list, model, bbb_model)

            df_results = pd.DataFrame(results)
            st.success(f"Screening complete: {len(df_results)} molecules")

            # Stats
            if "Activity_Score" in df_results.columns:
                n_active = (df_results["Activity_Score"] >= 0.5).sum()
                n_dual = (df_results["Dual_Satisfied"] == "⭐⭐").sum() if "Dual_Satisfied" in df_results.columns else 0

                c1, c2, c3 = st.columns(3)
                c1.metric("Total", len(df_results))
                c2.metric("Active", n_active, f"{n_active/len(df_results)*100:.1f}%")
                c3.metric("Dual-Satisfied ⭐", n_dual, f"{n_dual/len(df_results)*100:.1f}%")

            st.dataframe(df_results, use_container_width=True)

            # Download button
            csv = df_results.to_csv(index=False)
            st.download_button("📥 Download Results CSV", csv, "screening_results.csv", "text/csv")

# ── TAB 3: Chemical Space ──────────────────────────────────────────
with tab3:
    st.subheader("🗺️ Chemical Space Exploration")

    df_space, pca_model = compute_chemical_space()

    fig, ax = plt.subplots(figsize=(10, 7))
    inactive = df_space["active"] == 0
    active = df_space["active"] == 1

    ax.scatter(df_space.loc[inactive, "PC1"], df_space.loc[inactive, "PC2"],
               c="#95A5A6", s=25, alpha=0.5, edgecolors="white", linewidth=0.3,
               label=f"Inactive (n={inactive.sum()})")
    ax.scatter(df_space.loc[active, "PC1"], df_space.loc[active, "PC2"],
               c="#27AE60", s=35, alpha=0.7, edgecolors="black", linewidth=0.5,
               label=f"Active (n={active.sum()})")

    ax.set_xlabel(f"PC1 ({pca_model.explained_variance_ratio_[0]:.1%})", fontsize=11)
    ax.set_ylabel(f"PC2 ({pca_model.explained_variance_ratio_[1]:.1%})", fontsize=11)
    ax.set_title("Chemical Space of Training Set (PCA)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="best")
    ax.grid(alpha=0.3, linestyle="--")
    ax.axhline(y=0, color="k", linewidth=0.5, alpha=0.2)
    ax.axvline(x=0, color="k", linewidth=0.5, alpha=0.2)

    st.pyplot(fig)

    # Distribution plots
    col1, col2 = st.columns(2)
    with col1:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.hist(df_space.loc[inactive, "MW"], bins=25, alpha=0.6, color="#95A5A6", label="Inactive")
        ax2.hist(df_space.loc[active, "MW"], bins=25, alpha=0.6, color="#27AE60", label="Active")
        ax2.set_xlabel("Molecular Weight (Da)")
        ax2.set_ylabel("Count")
        ax2.set_title("MW Distribution")
        ax2.legend()
        st.pyplot(fig2)

    with col2:
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        ax3.hist(df_space.loc[inactive, "LogP"], bins=25, alpha=0.6, color="#95A5A6", label="Inactive")
        ax3.hist(df_space.loc[active, "LogP"], bins=25, alpha=0.6, color="#27AE60", label="Active")
        ax3.set_xlabel("LogP")
        ax3.set_ylabel("Count")
        ax3.set_title("LogP Distribution")
        ax3.legend()
        st.pyplot(fig3)

# ── TAB 4: CGAN Generator ─────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-title">🎨 CGAN 分子生成器 <span class="innovation-badge badge-green">创新点三</span></div>', unsafe_allow_html=True)

    st.markdown("""
    **Conditional GAN (WGAN-GP)** 以 `[噪声 z, 条件 c]` 为输入，生成 2048 维 ECFP4 分子指纹，
    再通过 Tanimoto 相似度检索回最接近的真实 SMILES。

    - 条件 `c = [target_activity, target_bbb]`，可控制生成方向
    - 生成器架构: `Linear(130→512→1024→2048) + LayerNorm + LeakyReLU + Sigmoid`
    - 判别器使用 WGAN-GP 梯度惩罚 (λ=10) 约束 1-Lipschitz 条件
    """)

    # 加载 CGAN 生成器
    cgan_generator, cgan_info = load_cgan_generator()

    if cgan_generator is None:
        st.warning(
            "⚠️ CGAN 生成器 checkpoint 未找到。请先运行训练:\n\n"
            "```\npython src/train/train_cgan.py --epochs 200\n```\n\n"
            "训练完成后，checkpoint 将保存为 `results/checkpoints/cgan_generator_epoch*.pt`，"
            "刷新本页即可使用。"
        )
    else:
        st.success(
            f"✅ CGAN 生成器已加载 | "
            f"Epoch: {cgan_info['epoch']} | "
            f"G Loss: {cgan_info['g_loss']:.4f} | "
            f"Checkpoint: `{cgan_info['filename']}`"
        )

        st.divider()

        # 条件控制
        st.markdown("### 生成条件")
        st.caption("通过调整滑块控制生成分子的目标属性方向。")

        col_c1, col_c2, col_c3 = st.columns(3)
        with col_c1:
            target_activity = st.slider(
                "目标活性 (Activity)", 0.0, 1.0, 0.8, 0.05,
                help="c[0]: 1.0 = 倾向生成高活性分子",
            )
        with col_c2:
            target_bbb = st.slider(
                "目标 BBB 穿透性", 0.0, 1.0, 0.8, 0.05,
                help="c[1]: 1.0 = 倾向生成高 BBB 穿透分子",
            )
        with col_c3:
            n_gen = st.slider(
                "生成数量", 1, 20, 5,
                help="每次生成的分子指纹数量",
            )

        if st.button("🚀 生成分子", type="primary", use_container_width=True):
            with st.spinner(f"正在生成 {n_gen} 个分子..."):
                ref_smiles = load_reference_smiles()
                results = generate_molecules(
                    cgan_generator, target_activity, target_bbb, n_gen, ref_smiles
                )
            # 缓存到 session_state (rerun 后仍能显示)
            st.session_state["cgan_results"] = results
            st.session_state["cgan_params"] = {
                "target_activity": target_activity,
                "target_bbb": target_bbb,
                "n_gen": n_gen,
            }
            # 切换到第一个 Tab 以便用户查看 / 预测
            st.success(f"✅ 已生成 {n_gen} 个分子指纹，每个检索回 Top-3 相似真实 SMILES")

        # 渲染结果 (不论是否刚生成, 只要 session_state 里有就显示)
        if "cgan_results" in st.session_state:
            results = st.session_state["cgan_results"]
            params = st.session_state.get("cgan_params", {})
            st.info(
                f"📋 上一生成: 目标活性={params.get('target_activity', 0):.2f}, "
                f"目标 BBB={params.get('target_bbb', 0):.2f}, "
                f"数量={params.get('n_gen', len(results))}"
            )
            for i, top_k in enumerate(results):
                st.markdown(f"#### 生成分子 #{i+1}")
                best_smiles, best_score = top_k[0]
                img = draw_mol(best_smiles)
                col_img, col_info = st.columns([1, 2])
                with col_img:
                    if img:
                        st.image(img, caption=f"Top-1: {best_smiles[:30]}...",
                                 use_container_width=True)
                with col_info:
                    st.metric("Tanimoto 相似度", f"{best_score:.4f}")
                    st.caption(f"SMILES: `{best_smiles}`")

                    # 预测按钮 (用 session_state 记录被点击的索引, 渲染放外层)
                    st.button(
                        f"🔍 预测 #{i+1} 的活性",
                        key=f"predict_gen_{i}",
                        use_container_width=True,
                        on_click=_set_cgan_pred_idx,
                        args=(i,),
                    )

                # 该分子的预测结果 (独立渲染, 不嵌套在 button 内)
                pred_idx = st.session_state.get("cgan_pred_idx")
                if pred_idx is not None and pred_idx == i:
                    pred_key = f"cgan_pred_result_{i}"
                    if pred_key not in st.session_state:
                        with st.spinner("正在预测..."):
                            gen_result, gen_err = predict_single(
                                best_smiles, model, bbb_model
                            )
                        st.session_state[pred_key] = {
                            "result": gen_result,
                            "err": gen_err,
                        }
                    pred_data = st.session_state[pred_key]
                    if pred_data["err"]:
                        st.error(f"预测失败: {pred_data['err']}")
                    else:
                        gr = pred_data["result"]
                        st.markdown("**🧪 预测结果**")
                        pcol1, pcol2 = st.columns(2)
                        with pcol1:
                            st.metric(
                                "Activity Score", f"{gr['activity']:.4f}",
                                delta="Active ✓" if gr["is_active"] else "Inactive ✗",
                            )
                        with pcol2:
                            if gr["bbb_score"] is not None:
                                st.metric(
                                    "BBB Score", f"{gr['bbb_score']:.4f}",
                                    delta="Pass ✓" if gr["bbb_pass"] else "Fail ✗",
                                )
                        # 同时填充到 Tab1 的 session_state, 用户可切到 Tab1 看完整面板
                        st.button(
                            f"📌 把 #{i+1} 加载到 Single Molecule Tab",
                            key=f"load_to_tab1_{i}",
                            on_click=_load_to_tab1,
                            args=(i, best_smiles),
                            use_container_width=False,
                        )
                        # 加载成功消息 (用 session_state 显示, 不嵌在 button 内)
                        loaded_msg = st.session_state.pop("_tab1_loaded_msg", None)
                        if loaded_msg:
                            st.success(loaded_msg)

                # Top-2 和 Top-3
                with st.expander("查看 Top-2 / Top-3 候选"):
                    for j, (smi, score) in enumerate(top_k[1:], start=2):
                        st.markdown(f"**Top-{j}** (Tanimoto: {score:.4f}): `{smi}`")

                st.divider()

# ── TAB 5: About ───────────────────────────────────────────────────
with tab5:
    st.markdown("""
    ## About This System

    This is an **AI-powered drug screening platform** for Parkinson's Disease,
    targeting **α-Synuclein aggregation inhibition**.

    ### Three Core Innovations

    1. **Multi-Modal Protein Representation** — Sequence (ESM-2) + Conformation (AlphaFold2) + Physicochemical properties, fused via 4-head Cross-Modal Attention. The attention weights across the three modalities are visualized in the **🔬 Single Molecule** tab for each predicted compound.

    2. **Aggregation Kinetics Modeling** — Sigmoid curve fitting (4PL + Savitzky-Golay, R²=0.996) + Residual MLP phase classifier (97% accuracy on 16,775 labeled samples) from 86 experimental ThT curves. The phase trajectory (Lag/Growth/Plateau) is predicted in the **🔬 Single Molecule** tab.

    3. **BBB Joint Optimization** — Adversarial Barrier Loss for joint activity+BBB training + Conditional GAN (WGAN-GP) for generating BBB-penetrating candidate fingerprints. The CGAN generator is available in the **🎨 CGAN Generator** tab.

    ### Data Sources

    - **ChEMBL v34**: α-Synuclein inhibitors (356 unique compounds, Target: CHEMBL6152)
    - **B3DB**: Blood-Brain Barrier penetration (7,807 compounds)
    - **AlphaFold DB**: α-Synuclein structure (UniProt P37840)
    - **Stevenson et al. 2025 PNAS**: ThT aggregation kinetics (86 curves)

    ### Citation

    This system was developed for academic drug discovery research on Parkinson's Disease.
    """)
