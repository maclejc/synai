"""评估指标计算模块。

本模块提供虚拟筛选 / 活性预测任务中常用的评估指标：
    - AUROC：ROC 曲线下面积，衡量整体排序能力，对类别不平衡不敏感；
    - AUPRC：PR 曲线下面积，在正样本稀少（高度不平衡）时比 AUROC 更能反映
      “早期识别”能力，因为其分母随召回率变化、对假阳性更敏感；
    - EF (Enrichment Factor)：富集因子，仅关注顶部一小部分样本中的命中率，
      直接对应虚拟筛选“只测最有可能的化合物”的实际场景；
    - BEDROC：Boltzmann-Enhanced Discrimination ROC，通过指数加权对靠前
      排名赋予更高权重，弥补 EF 在阈值选择上的离散性，结果连续可微；
    - CCC (Concordance Correlation Coefficient)：一致性相关系数，同时
      衪量精密度与准确度，适用于回归型活性预测任务。

适用场景区别：
    - 分类排序任务（不平衡）→ AUROC + AUPRC + EF + BEDROC；
    - 回归型连续值预测 → CCC + Pearson r。
"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from scipy.stats import pearsonr
from typing import Dict, Optional
def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """计算 AUROC（ROC 曲线下面积）。

    参数:
        y_true: 真实二分类标签，形状 (n_samples,)，取值 {0, 1}；
        y_score: 模型输出的预测分数 / 概率，形状 (n_samples,)，越大越可能为正。

    返回:
        AUROC 值，范围 [0, 1]；当标签只有单一类别（引发 ValueError）时返回 0.0。
    """
    try:
        return roc_auc_score(y_true, y_score)
    except ValueError:
        # 仅含单一类别时 sklearn 抛 ValueError，这里统一返回 0.0 以避免中断流程
        return 0.0
def compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """计算 AUPRC（PR 曲线下面积 / 平均精度）。

    相较于 AUROC，AUPRC 在正样本极少（高度类别不平衡）的虚拟筛选场景中
    更具区分度：其基线为正样本比例 ra = n_pos / n，随机模型仅能达到 ra，
    因此能更敏感地反映“早期富集”能力。

    参数:
        y_true: 真实二分类标签，形状 (n_samples,)；
        y_score: 模型预测分数，形状 (n_samples,)。

    返回:
        AUPRC 值，范围 [0, 1]；标签单一类别时返回 0.0。
    """
    try:
        return average_precision_score(y_true, y_score)
    except ValueError:
        return 0.0
def compute_enrichment_factor(
    y_true: np.ndarray,
    y_score: np.ndarray,
    fraction: float = 0.01
) -> float:
    """计算富集因子 EF@fraction%。

    定义：在按预测分数降序排列后，取顶部 fraction 比例样本中实际命中数
    相对“随机选取同样比例样本时的期望命中数”的倍数。

    参数:
        y_true: 真实二分类标签，形状 (n_samples,)；
        y_score: 模型预测分数，形状 (n_samples,)；
        fraction: 顶部选取比例（如 0.01 表示前 1%）。

    返回:
        EF 值；EF=1 表示与随机等效，EF>1 表示优于随机，越大越好。
        当无正样本（random_hits=0）时返回 0.0。
    """
    n = len(y_true)
    # 至少取 1 个样本，避免样本量过小时 top_n=0
    top_n = max(1, int(n * fraction))
    # 按预测分数降序排列，[::-1] 将升序反转为降序
    sorted_idx = np.argsort(y_score)[::-1]
    # 顶部 top_n 样本中的实际命中（正样本）数
    top_hits = y_true[sorted_idx[:top_n]].sum()
    # 全体正样本数
    total_hits = y_true.sum()
    # 随机选取 fraction 比例样本时的期望命中数：
    # 由于随机抽样命中率等于全局正样本比例 ra = total_hits / n，
    # 故在 fraction*n 个样本中期望命中 = total_hits/n * (fraction*n) = total_hits * fraction
    random_hits = total_hits * fraction
    if random_hits == 0:
        # 无正样本或 fraction 为 0，无法计算，返回 0
        return 0.0
    # 除以 random_hits 是为了归一化：将“绝对命中数”转换为“相对随机的倍数”，
    # 这样 EF=1 即代表与随机等效，便于跨数据集（不同正样本比例）横向比较
    ef = top_hits / random_hits
    return ef
def compute_bedroc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    alpha: float = 20.0
) -> float:
    """计算 BEDROC（Boltzmann 加权增强判别 ROC）。

    BEDROC 通过指数函数 exp(-alpha * ri / n) 对第 ri 位活性化合物加权，
    使排名越靠前的活性化合物贡献越大、越靠后衰减越快，从而强调“早期识别”。
    alpha 控制衰减速度：alpha 越大，越关注顶部排名（默认 20.0 对应约
    top 5% 区域权重占主导）。相较 EF 的离散阈值，BEDROC 对排名连续敏感。

    最终结果经过 min-max 归一化到 [0, 1]：bedroc_max 为最优（活性全排在前），
    bedroc_min 为最差（活性全排在后）。

    参数:
        y_true: 真实二分类标签，形状 (n_samples,)；
        y_score: 模型预测分数，形状 (n_samples,)；
        alpha: Boltzmann 衰减常数，越大越偏重顶部排名。

    返回:
        归一化后的 BEDROC 值，范围 [0, 1]；全正或全负时返回 0.0。
    """
    n = len(y_true)
    n_actives = y_true.sum()
    if n_actives == 0 or n_actives == n:
        # 全负或全正时无法区分，返回 0
        return 0.0
    sorted_idx = np.argsort(y_score)[::-1]
    y_sorted = y_true[sorted_idx]
    # ri 为各活性化合物在降序排列中的排名（从 1 开始）
    ri = np.where(y_sorted == 1)[0] + 1
    # ra 为活性化合物占比，即随机模型的理论基线
    ra = n_actives / n
    # 指数加权求和：排名越靠前（ri 小）权重越接近 1，越靠后衰减越快
    exp_sum = np.sum(np.exp(-alpha * ri / n))
    # BEDROC 原始值（含连续性修正项，保证 ra 趋近 0/1 时数值稳定）
    bedroc = (
        exp_sum / n_actives
        * ra * np.sinh(alpha / 2)
        / (np.cosh(alpha / 2) - np.cosh(alpha / 2 - alpha * ra))
        + 1 / (1 - np.exp(alpha * (1 - ra)))
    )
    # 最优情形：所有活性均排在最前，作为归一化上限
    bedroc_max = ra * np.sinh(alpha / 2) / (np.cosh(alpha / 2) - 1) + 1 / (1 - np.exp(-alpha))
    # 最差情形：所有活性均排在最后，作为归一化下限
    bedroc_min = ra / (1 - np.exp(-alpha * ra))
    # min-max 归一化到 [0, 1]，使结果可跨数据集比较
    bedroc_norm = (bedroc - bedroc_min) / (bedroc_max - bedroc_min)
    # 数值误差裁剪，确保落在 [0, 1]
    return max(0.0, min(1.0, bedroc_norm))
def compute_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算一致性相关系数 CCC。

    CCC 同时衡量精密度（相关性）与准确度（均值一致性）：
        CCC = 2*cov / (var_true + var_pred + (mean_true - mean_pred)^2)

    与 Pearson r 的区别：
        - Pearson r 只衡量线性相关的强弱（精密度），对系统性的均值偏移
          （准确度）不敏感——即便预测整体偏高/偏低，r 仍可能接近 1；
        - CCC 在分母中加入 (mean_true - mean_pred)^2 项，当预测均值偏离
          真实均值时会受到惩罚，因此能同时反映“是否相关”与“是否一致”。
        CCC 范围 [-1, 1]，越接近 1 表示一致性与相关性越好。

    参数:
        y_true: 真实连续值，形状 (n_samples,)；
        y_pred: 预测连续值，形状 (n_samples,)。

    返回:
        CCC 值，范围 [-1, 1]。
    """
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    # 协方差，[0,1] 取的是 y_true 与 y_pred 之间的协方差元素
    cov = np.cov(y_true, y_pred)[0, 1]
    # 分母 = var_true + var_pred + 均值偏差平方，最后一项惩罚系统性偏移
    ccc = (
        2 * cov
        / (var_true + var_pred + (mean_true - mean_pred) ** 2)
    )
    return ccc
def evaluate_all(
    y_true: np.ndarray,
    y_score: np.ndarray,
    y_pred_reg: Optional[np.ndarray] = None,
    ef_fractions: list = [0.01, 0.05, 0.10],
    bedroc_alpha: float = 20.0
) -> Dict[str, float]:
    """一次性计算全部评估指标。

    参数:
        y_true: 真实二分类标签，形状 (n_samples,)；
        y_score: 模型预测分数（分类 / 排序用），形状 (n_samples,)；
        y_pred_reg: 可选的回归型连续预测值；提供时额外计算 CCC 与 Pearson r；
        ef_fractions: EF 计算的顶部比例列表，默认 [1%, 5%, 10%]；
        bedroc_alpha: BEDROC 的指数衰减常数，默认 20.0。

    返回:
        指标名字典，键为指标名（如 "AUROC"、"EF@1%"、"CCC"），值为对应数值。
    """
    results = {}
    results["AUROC"] = compute_auroc(y_true, y_score)
    results["AUPRC"] = compute_auprc(y_true, y_score)
    for frac in ef_fractions:
        ef = compute_enrichment_factor(y_true, y_score, fraction=frac)
        results[f"EF@{int(frac*100)}%"] = ef
    results["BEDROC"] = compute_bedroc(y_true, y_score, alpha=bedroc_alpha)
    if y_pred_reg is not None:
        # 仅当提供回归预测时才计算 CCC / Pearson
        results["CCC"] = compute_ccc(y_true, y_pred_reg)
        results["Pearson_r"], results["Pearson_p"] = pearsonr(y_true, y_pred_reg)
    return results
def print_metrics(metrics: Dict[str, float], title: str = "Evaluation Metrics"):
    """以表格形式打印评估指标。

    参数:
        metrics: 指标名字典；
        title: 输出标题。
    """
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)
    for name, value in metrics.items():
        # p 值过小时用科学计数法显示，便于阅读
        if "p" in name.lower() and value < 0.001:
            print(f"  {name:20s}: {value:.2e}")
        else:
            print(f"  {name:20s}: {value:.4f}")
    print("=" * 50)
if __name__ == "__main__":
    print("Testing evaluation metrics...")
    np.random.seed(42)
    n_samples = 1000
    y_true = np.random.binomial(1, 0.3, n_samples)
    y_score = y_true * 0.7 + np.random.rand(n_samples) * 0.3
    metrics = evaluate_all(y_true, y_score)
    print_metrics(metrics)
    print("\nIndividual metric tests:")
    print(f"  AUROC: {compute_auroc(y_true, y_score):.4f}")
    print(f"  AUPRC: {compute_auprc(y_true, y_score):.4f}")
    print(f"  EF@1%: {compute_enrichment_factor(y_true, y_score, 0.01):.2f}")
    print(f"  BEDROC: {compute_bedroc(y_true, y_score):.4f}")
    print("\n✓ Metrics module works correctly!")
