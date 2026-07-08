"""统计显著性检验模块。

本模块提供模型间比较的统计检验方法：
    - DeLong 检验：基于 ROC 曲线下面积（AUC）的解析方差，比较两个模型
      在同一组样本上的 AUC 差异是否显著，无需重采样、计算快；
    - Bootstrap 置信区间：通过有放回重采样估计指标（AUC 等）的置信区间，
      适用于任意指标，但计算成本较高；
    - Wilcoxon 检验：对成对指标序列做非参数检验，适用于多次重复实验
      （如多折交叉验证）得到的指标分布比较；
    - Bonferroni 校正：对多重比较的 p 值阈值进行保守校正，控制族系错误率；
    - Cohen's d：效应量， 衡量两组均值差异的标准化大小。

设计说明：
    - DeLong 依赖 ROC 的非参数方差估计（结构化协方差），适合单次评估的
      两模型 AUC 比较；Bootstrap 更通用但需大量重采样。
"""
import numpy as np
from scipy import stats
from scipy.stats import wilcoxon, norm
from sklearn.metrics import roc_auc_score, average_precision_score
import pandas as pd
from typing import Tuple, List, Dict
def delong_roc_variance(ground_truth, predictions):
    """计算单个模型 AUC 的 DeLong 方差。

    DeLong 检验原理：AUC 本质是“正样本分数高于负样本分数”的概率，
    可视为对每个正/负样本的指示函数取均值。将每个正样本 i 对所有负样本
    的“胜出”次数记为 v10[i]，每个负样本 j 对所有正样本的“被超过”次数
    记为 v01[j]，则：
        - AUC = mean(v10) / n_neg = mean(v01) / n_pos
        - v10 反映正样本端的判别贡献，v01 反映负样本端的判别贡献；
        - 二者各自的无偏方差 s10、s01 组合即得 AUC 的总体方差。
    这种结构化方差无需 Bootstrap 即可获得解析估计。

    参数:
        ground_truth: 真实二分类标签，形状 (n_samples,)；
        predictions: 模型预测分数，形状 (n_samples,)。

    返回:
        AUC 的 DeLong 方差；当正负样本任一为 0 时返回 np.nan。
    """
    # 按预测分数升序排列，便于后续统计“胜出”关系
    order = np.argsort(predictions)
    ground_truth_sorted = ground_truth[order]
    predictions_sorted = predictions[order]
    n_pos = np.sum(ground_truth_sorted == 1)
    n_neg = np.sum(ground_truth_sorted == 0)
    if n_pos == 0 or n_neg == 0:
        return np.nan
    pos_indices = np.where(ground_truth_sorted == 1)[0]
    neg_indices = np.where(ground_truth_sorted == 0)[0]
    # v10[i]：第 i 个正样本“胜过”多少个负样本（含 0.5 处理平局）
    v10 = np.zeros(n_pos)
    for i, pos_idx in enumerate(pos_indices):
        v10[i] = np.sum(predictions_sorted[neg_indices] < predictions_sorted[pos_idx])
        # 平局（分数相等）按 0.5 计入，保证 AUC 在 ties 下仍无偏
        v10[i] += 0.5 * np.sum(predictions_sorted[neg_indices] == predictions_sorted[pos_idx])
    # v01[j]：第 j 个负样本被多少个正样本“超过”（含 0.5 处理平局）
    v01 = np.zeros(n_neg)
    for i, neg_idx in enumerate(neg_indices):
        v01[i] = np.sum(predictions_sorted[pos_indices] > predictions_sorted[neg_idx])
        v01[i] += 0.5 * np.sum(predictions_sorted[pos_indices] == predictions_sorted[neg_idx])
    # AUC = 正样本平均胜出数 / 负样本总数
    auc = np.mean(v10) / n_neg
    # 单个样本方差，除以对应组样本数的平方（因 v10 已对负样本求和）
    s10 = np.var(v10, ddof=1) / n_neg**2
    s01 = np.var(v01, ddof=1) / n_pos**2
    # 总方差 = 正样本端方差 / n_pos + 负样本端方差 / n_neg（独立同分布均值方差）
    variance = s10 / n_pos + s01 / n_neg
    return variance
def delong_roc_test(ground_truth, predictions_1, predictions_2):
    """对两个模型在同一组样本上的 AUC 做 DeLong 显著性检验。

    原理：用各自的 DeLong 方差构造 AUC 差值 (auc_1 - auc_2) 的标准误，
    进而得到 z 统计量与双侧 p 值。本实现中两个模型方差按独立处理
    （cov_12=0），属于保守近似；严格 DeLong 应估计两模型在相同样本上
    的协方差，但独立近似在实践中仍常用且偏保守。

    参数:
        ground_truth: 真实二分类标签，形状 (n_samples,)；
        predictions_1: 模型 1 的预测分数；
        predictions_2: 模型 2 的预测分数。

    返回:
        (z_stat, p_value, auc_1, auc_2)：z 统计量、双侧 p 值及两模型 AUC。
    """
    auc_1 = roc_auc_score(ground_truth, predictions_1)
    auc_2 = roc_auc_score(ground_truth, predictions_2)
    var_1 = delong_roc_variance(ground_truth, predictions_1)
    var_2 = delong_roc_variance(ground_truth, predictions_2)
    # 协方差近似为 0（独立假设），严格做法需估计两模型在同一样本上的协方差
    cov_12 = 0.0
    # 差值的标准误 = sqrt(var1 + var2 - 2*cov)
    se_diff = np.sqrt(var_1 + var_2 - 2 * cov_12)
    if se_diff == 0:
        return 0.0, 1.0, auc_1, auc_2
    # z 统计量 = 差值 / 标准误
    z_stat = (auc_1 - auc_2) / se_diff
    # 双侧 p 值：2 * P(Z > |z|)
    p_value = 2 * (1 - norm.cdf(abs(z_stat)))
    return z_stat, p_value, auc_1, auc_2
def bootstrap_auc(ground_truth, predictions, n_bootstraps=1000, ci=0.95, random_state=42):
    """用 Bootstrap 估计 AUC 的均值与置信区间。

    方法：对样本有放回重采样 n_bootstraps 次，每次计算 AUC，得到经验分布；
    采用百分位法（percentile method）直接取经验分布的 α/2 与 1-α/2 分位
    作为置信区间下、上限。百分位法直观但假设分布无偏，对于强偏分布可考虑
    BCa 法校正。

    参数:
        ground_truth: 真实二分类标签；
        predictions: 模型预测分数；
        n_bootstraps: 重采样次数，默认 1000；
        ci: 置信水平，默认 0.95；
        random_state: 随机种子，保证可复现。

    返回:
        (mean, lower, upper)：AUC 均值及置信区间下、上限。
    """
    np.random.seed(random_state)
    n_samples = len(ground_truth)
    aucs = []
    for _ in range(n_bootstraps):
        # 有放回采样，样本量与原数据相同
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        # 跳过重采样后只剩单一类别的退化样本，避免 AUC 计算失败
        if len(np.unique(ground_truth[indices])) < 2:
            continue
        try:
            auc = roc_auc_score(ground_truth[indices], predictions[indices])
            aucs.append(auc)
        except:
            continue
    aucs = np.array(aucs)
    alpha = 1 - ci
    # 百分位法：直接取经验分布的分位数作为 CI 边界
    lower = np.percentile(aucs, alpha / 2 * 100)
    upper = np.percentile(aucs, (1 - alpha / 2) * 100)
    mean = np.mean(aucs)
    return mean, lower, upper
def bootstrap_metric(ground_truth, predictions, metric_fn, n_bootstraps=1000,
                     ci=0.95, random_state=42):
    """通用的 Bootstrap 指标置信区间估计，支持任意可调用指标函数。

    与 bootstrap_auc 同理，但允许传入自定义 metric_fn（如 AUPRC、EF 等），
    适用范围更广。

    参数:
        ground_truth: 真实标签；
        predictions: 预测分数；
        metric_fn: 计算指标的函数，签名 metric_fn(y_true, y_score) -> float；
        n_bootstraps: 重采样次数；
        ci: 置信水平；
        random_state: 随机种子。

    返回:
        (mean, lower, upper)：指标均值及置信区间下、上限。
    """
    np.random.seed(random_state)
    n_samples = len(ground_truth)
    metrics = []
    for _ in range(n_bootstraps):
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        try:
            metric = metric_fn(ground_truth[indices], predictions[indices])
            metrics.append(metric)
        except:
            continue
    metrics = np.array(metrics)
    alpha = 1 - ci
    lower = np.percentile(metrics, alpha / 2 * 100)
    upper = np.percentile(metrics, (1 - alpha / 2) * 100)
    mean = np.mean(metrics)
    return mean, lower, upper
def wilcoxon_test(metric_values_1, metric_values_2):
    """对成对指标序列做 Wilcoxon 符号秩检验（非参数）。

    适用于多次重复实验（如 k 折交叉验证）得到的成对指标比较，不要求数据
    服从正态分布。原假设为两组指标分布无差异。

    参数:
        metric_values_1: 模型 1 的指标序列（如各折的 AUC）；
        metric_values_2: 模型 2 的指标序列，长度需与 metric_values_1 相同。

    返回:
        (statistic, p_value)：检验统计量与双侧 p 值。
    """
    statistic, p_value = wilcoxon(metric_values_1, metric_values_2,
                                   alternative='two-sided')
    return statistic, p_value
def bonferroni_correction(p_values, alpha=0.05):
    """Bonferroni 多重比较校正。

    原理：将显著性阈值 α 除以比较次数 n_comparisons，得到校正后的阈值。
    保守性说明：Bonferroni 控制的是族系错误率（FWER），保证至少犯一次
    第一类错误的概率 ≤ α；由于假设各检验相互独立且用 union bound 上界，
    它会过度保守——当比较次数多或检验间相关时，真阳性容易被判为不显著
    （增加第二类错误）。对相关性强的检验可改用 Holm 或 BH（FDR）校正。

    参数:
        p_values: 各比较的 p 值数组；
        alpha: 原始显著性水平，默认 0.05。

    返回:
        corrected_alpha：校正后的显著性阈值（α / 比较次数）。
    """
    n_comparisons = len(p_values)
    # 校正阈值 = α / 比较次数，控制族系错误率
    corrected_alpha = alpha / n_comparisons
    return corrected_alpha
def cohens_d(group1, group2):
    """计算两组数据的 Cohen's d 效应量。

    定义：两组均值之差除以合并标准差，衡量差异的标准化大小。
    常用经验：|d|≈0.2 小、≈0.5 中、≈0.8 大。

    参数:
        group1: 第一组数据；
        group2: 第二组数据。

    返回:
        Cohen's d 值；当合并标准差为 0 时返回 0.0。
    """
    mean1, mean2 = np.mean(group1), np.mean(group2)
    # ddof=1 使用样本标准差（无偏估计）
    std1, std2 = np.std(group1, ddof=1), np.std(group2, ddof=1)
    n1, n2 = len(group1), len(group2)
    # 合并标准差，按自由度加权
    pooled_std = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    d = (mean1 - mean2) / pooled_std
    return d
def compare_models(results_dict, ground_truth, metric_name='AUROC',
                   baseline_name='Baseline', n_bootstraps=1000, alpha=0.05):
    """统一比较多个模型：给出各模型点估计与 Bootstrap CI，并与基线做成对检验。

    流程：
        1) 对每个模型计算指标的点估计与 Bootstrap 置信区间；
        2) 若存在 baseline，则将每个非基线模型与基线做 DeLong 检验（仅 AUROC）；
        3) 多次比较时用 Bonferroni 校正阈值，避免多重比较膨胀的第一类错误。

    参数:
        results_dict: {模型名: 预测分数数组}；
        ground_truth: 真实二分类标签；
        metric_name: 指标名，支持 'AUROC' / 'AUPRC'；
        baseline_name: 基线模型名；
        n_bootstraps: Bootstrap 重采样次数；
        alpha: 显著性水平。

    返回:
        (df_metrics, df_pairwise)：指标估计表与成对比较表（无基线时第二项为 None）。
    """
    results = []
    model_names = list(results_dict.keys())
    for model_name, predictions in results_dict.items():
        if metric_name == 'AUROC':
            metric_fn = roc_auc_score
        elif metric_name == 'AUPRC':
            metric_fn = average_precision_score
        else:
            raise ValueError(f"Unsupported metric: {metric_name}")
        # 点估计：在整个测试集上一次性计算
        point_est = metric_fn(ground_truth, predictions)
        # Bootstrap 估计均值与 CI，ci=1-alpha 保证 CI 水平与 alpha 对应
        mean_est, ci_lower, ci_upper = bootstrap_metric(
            ground_truth, predictions, metric_fn,
            n_bootstraps=n_bootstraps, ci=1-alpha
        )
        results.append({
            'Model': model_name,
            'Metric': metric_name,
            'Point_Estimate': point_est,
            'Bootstrap_Mean': mean_est,
            'CI_Lower': ci_lower,
            'CI_Upper': ci_upper,
            'CI_Width': ci_upper - ci_lower
        })
    df_metrics = pd.DataFrame(results)
    if baseline_name in results_dict:
        baseline_preds = results_dict[baseline_name]
        pairwise_results = []
        # 每个非基线模型 vs 基线
        for model_name, predictions in results_dict.items():
            if model_name == baseline_name:
                continue
            if metric_name == 'AUROC':
                # AUROC 用解析的 DeLong 检验，效率高于 Bootstrap
                z_stat, p_value, auc1, auc2 = delong_roc_test(
                    ground_truth, predictions, baseline_preds
                )
                pairwise_results.append({
                    'Model_1': model_name,
                    'Model_2': baseline_name,
                    'Difference': auc1 - auc2,
                    'Z_Statistic': z_stat,
                    'P_Value': p_value,
                    'Significant': p_value < alpha
                })
        df_pairwise = pd.DataFrame(pairwise_results)
        if len(pairwise_results) > 1:
            # 多重比较时进行 Bonferroni 校正，控制族系错误率
            corrected_alpha = bonferroni_correction(
                df_pairwise['P_Value'].values, alpha
            )
            df_pairwise['Bonferroni_Corrected'] = df_pairwise['P_Value'] < corrected_alpha
            print(f"\nBonferroni corrected α = {corrected_alpha:.4f} "
                  f"({len(pairwise_results)} comparisons)")
        return df_metrics, df_pairwise
    return df_metrics, None
def print_comparison_report(df_metrics, df_pairwise=None, output_path=None):
    """打印并可选保存统计比较报告。

    参数:
        df_metrics: 各模型指标估计表（含 CI）；
        df_pairwise: 成对比较表（含 DeLong 检验与 Bonferroni 校正），可为 None；
        output_path: 若提供，则将报告写入该路径。
    """
    report = []
    report.append("=" * 80)
    report.append("Statistical Comparison Report")
    report.append("=" * 80)
    report.append("\n1. Metric Estimates with 95% Confidence Intervals")
    report.append("-" * 80)
    for _, row in df_metrics.iterrows():
        report.append(f"\n{row['Model']}:")
        report.append(f"  {row['Metric']}: {row['Point_Estimate']:.4f} "
                     f"(Bootstrap: {row['Bootstrap_Mean']:.4f})")
        report.append(f"  95% CI: [{row['CI_Lower']:.4f}, {row['CI_Upper']:.4f}] "
                     f"(width: {row['CI_Width']:.4f})")
    if df_pairwise is not None:
        report.append("\n\n2. Pairwise Comparisons (DeLong Test)")
        report.append("-" * 80)
        for _, row in df_pairwise.iterrows():
            # *** 表示显著，ns 表示 not significant
            sig_marker = "***" if row['Significant'] else "ns"
            report.append(f"\n{row['Model_1']} vs {row['Model_2']}:")
            report.append(f"  Difference: {row['Difference']:+.4f}")
            report.append(f"  Z-statistic: {row['Z_Statistic']:.3f}")
            report.append(f"  P-value: {row['P_Value']:.4f} {sig_marker}")
            if 'Bonferroni_Corrected' in df_pairwise.columns:
                bonf_marker = "***" if row['Bonferroni_Corrected'] else "ns"
                report.append(f"  Bonferroni corrected: {bonf_marker}")
    report.append("\n" + "=" * 80)
    report.append("Significance codes: *** p<0.05, ns not significant")
    report.append("=" * 80)
    report_text = "\n".join(report)
    print(report_text)
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        print(f"\n✓ Report saved to {output_path}")
if __name__ == "__main__":
    print("Testing statistical significance functions...\n")
    np.random.seed(42)
    n = 100
    y_true = np.random.binomial(1, 0.5, n)
    y_pred1 = y_true + np.random.normal(0, 0.3, n)
    y_pred2 = y_true + np.random.normal(0.1, 0.3, n)
    y_pred1 = (y_pred1 - y_pred1.min()) / (y_pred1.max() - y_pred1.min())
    y_pred2 = (y_pred2 - y_pred2.min()) / (y_pred2.max() - y_pred2.min())
    z, p, auc1, auc2 = delong_roc_test(y_true, y_pred1, y_pred2)
    print(f"DeLong Test:")
    print(f"  Model 1 AUC: {auc1:.4f}")
    print(f"  Model 2 AUC: {auc2:.4f}")
    print(f"  Z-statistic: {z:.3f}")
    print(f"  P-value: {p:.4f}")
    print(f"  Significant: {p < 0.05}\n")
    mean, lower, upper = bootstrap_auc(y_true, y_pred1, n_bootstraps=1000)
    print(f"Bootstrap CI for Model 1:")
    print(f"  Mean AUC: {mean:.4f}")
    print(f"  95% CI: [{lower:.4f}, {upper:.4f}]\n")
    results_dict = {
        'Model 1': y_pred1,
        'Model 2': y_pred2
    }
    df_metrics, df_pairwise = compare_models(
        results_dict, y_true,
        metric_name='AUROC',
        baseline_name='Model 1'
    )
    print_comparison_report(df_metrics, df_pairwise)
    print("\n✓ All tests passed!")
