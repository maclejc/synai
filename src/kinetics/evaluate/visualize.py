"""动力学基础可视化模块。

本模块负责 α-Syn 聚合动力学实验数据的基础探索性可视化（EDA），
包括：所有原始曲线总览、Sigmoid 拟合示例、时间点相分布统计。

与 visualize_complete.py 的区别：
    - 本模块聚焦于"数据本身"的探索性展示，不依赖任何训练好的模型，
      适用于流程早期的数据质量检查与分布概览。
    - visualize_complete.py 则涉及训练好的 PhaseClassifier 模型，
      用于生成混淆矩阵、相图等需要模型推理的进阶可视化。
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils.paths import resolve

sns.set_style("whitegrid")

def plot_all_curves_overview():
    """绘制所有实验条件下的 ThT 荧光曲线总览图。

    功能：
        分别从 DMPS 与 DMPS_DMPC 两张数据表中读取原始曲线，
        按 (asyn 浓度, DMPS 浓度/实验组, replicate) 分组后叠加绘制，
        输出 1×2 子图到 results/figures/kinetics/eda_all_curves.{pdf,png}。

    说明：
        - 之所以分两个子图（DMPS sheet vs DMPS_DMPC sheet）：
          两张 sheet 对应不同的实验体系——DMPS sheet 仅含 α-Syn + DMPS 单一变量，
          而 DMPS_DMPC sheet 引入了 DMPS/DMPC 比例变量（ratio_value）。
          两者时间尺度（220h vs 170h）和分组维度均不同，分开绘制避免坐标轴尺度混淆。
        - 按实验条件分组绘制：将同一条件下不同 replicate 视为同一组，
          半透明叠加（alpha=0.3）可以同时观察组内一致性与组间差异，
          是聚合动力学 EDA 的标准做法。
    """
    df_dmps = pd.read_csv(str(resolve("data", "processed", "kinetics", "dmps_curves.csv")))
    df_dmpc = pd.read_csv(str(resolve("data", "processed", "kinetics", "dmps_dmpc_curves.csv")))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # DMPS sheet：仅以 (α-Syn, DMPS, replicate) 作为分组键，每条曲线为一个 replicate
    for (asyn, dmps, rep), grp in df_dmps.groupby(['asyn_uM', 'dmps_uM', 'replicate']):
        grp_sorted = grp.sort_values('time')  # 保证时间序列单调递增，避免折线回绕
        axes[0].plot(grp_sorted['time'], grp_sorted['ThT'], alpha=0.3, lw=0.8)

    axes[0].set_xlabel('Time (hours)', fontsize=12)
    axes[0].set_ylabel('ThT Fluorescence', fontsize=12)
    axes[0].set_title('DMPS Sheet (42 curves)', fontsize=13, fontweight='bold')
    axes[0].set_xlim(0, 220)  # DMPS sheet 实验时长上限约 220h

    # DMPS_DMPC sheet：以 (实验组, 比例值, replicate) 作为分组键
    for (eg, rv, rep), grp in df_dmpc.groupby(['exp_group', 'ratio_value', 'replicate']):
        grp_sorted = grp.sort_values('time')
        axes[1].plot(grp_sorted['time'], grp_sorted['ThT'], alpha=0.3, lw=0.8)

    axes[1].set_xlabel('Time (hours)', fontsize=12)
    axes[1].set_ylabel('ThT Fluorescence', fontsize=12)
    axes[1].set_title('DMPS_DMPC Sheet (44 curves)', fontsize=13, fontweight='bold')
    axes[1].set_xlim(0, 170)  # DMPS_DMPC sheet 实验时长上限约 170h

    plt.tight_layout()
    plt.savefig(str(resolve("results", "figures", "kinetics", "eda_all_curves.pdf")), dpi=300, bbox_inches='tight')
    plt.savefig(str(resolve("results", "figures", "kinetics", "eda_all_curves.png")), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved eda_all_curves.pdf/.png")


def plot_sigmoid_fits():
    """展示若干条高质量 Sigmoid 拟合曲线及关键时间点标记。

    功能：
        从 kinetic_params.csv 中筛选 fit_quality=='good' 的前 4 条曲线，
        在 2×2 子图中绘制原始散点与 Sigmoid 拟合曲线，并标注三个关键时间点，
        输出到 results/figures/kinetics/sigmoid_fitting_examples.{pdf,png}。

    说明：
        - sigmoid_model 公式：F(t) = F_min + (F_max - F_min) / (1 + exp(-k*(t-t_half)))
          其中 F_min 为起始基线荧光，F_max 为平台期荧光，
          k 为表观聚合速率常数（1/h），t_half 为达到半数荧光的时间点。
          该四参数 Logistic 模型是描述淀粉样聚合动力学的经典参数化形式。
        - 只取 fit_quality=='good' 的前 4 条：用于"示例展示"，
          拟合质量差的曲线拟合参数不可靠，展示出来会误导读者；
          前 4 条保证 2×2 布局美观且控制作图成本。
        - 三条垂直线物理意义：
            t_lag      —— 延迟期结束/生长期开始（成核完成）
            t_half     —— 荧光达到 (F_min+F_max)/2 的时刻（生长中点）
            t_plateau  —— 进入平台期（聚合接近完成）
    """
    def sigmoid_model(t, F_min, F_max, k, t_half):
        """四参数 Logistic（Sigmoid）模型，描述 α-Syn 聚合动力学曲线。"""
        return F_min + (F_max - F_min) / (1 + np.exp(-k * (t - t_half)))

    df = pd.read_csv(str(resolve("data", "processed", "kinetics", "all_curves_long.csv")))
    params = pd.read_csv(str(resolve("data", "processed", "kinetics", "kinetic_params.csv")))

    # 仅取拟合质量为 good 的前 4 条，保证示例图的可解释性与排版一致性
    good_params = params[params['fit_quality'] == 'good'].head(4)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()  # 展平便于按 idx 索引

    for idx, (_, row) in enumerate(good_params.iterrows()):
        cid = row['curve_id']
        sub = df[df['curve_id'] == cid].sort_values('time')
        time = sub['time'].values
        ThT = sub['ThT'].values

        # 在原始时间区间内均匀采样 500 点，绘制平滑的拟合曲线
        T_fit = np.linspace(time.min(), time.max(), 500)
        ThT_fit = sigmoid_model(T_fit, row['F_min'], row['F_max'], row['k'], row['t_half'])

        ax = axes[idx]
        ax.scatter(time, ThT, s=2, alpha=0.4, color='gray', label='Raw ThT')
        ax.plot(T_fit, ThT_fit, lw=2, color='crimson', label=f'Sigmoid (R²={row["r_squared"]:.3f})')
        # 三条垂直线分别标注 lag 期结束、生长中点、平台期开始
        ax.axvline(row['t_lag'], ls='--', color='orange', lw=1.5, label=f't_lag={row["t_lag"]:.1f}h')
        ax.axvline(row['t_half'], ls='--', color='green', lw=1.5, label=f't_half={row["t_half"]:.1f}h')
        ax.axvline(row['t_plateau'], ls='--', color='purple', lw=1.5, label=f't_plat={row["t_plateau"]:.1f}h')

        ax.set_xlabel('Time (hours)')
        ax.set_ylabel('ThT Fluorescence')
        ax.set_title(f'Curve {cid}', fontweight='bold')
        ax.legend(fontsize=8, loc='best')
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(resolve("results", "figures", "kinetics", "sigmoid_fitting_examples.pdf")), dpi=300, bbox_inches='tight')
    plt.savefig(str(resolve("results", "figures", "kinetics", "sigmoid_fitting_examples.png")), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved sigmoid_fitting_examples.pdf/.png")

def plot_phase_distribution():
    """统计并绘制所有时间点在三阶段（Lag/Growth/Plateau）的分布柱状图。

    功能：
        读取 phase_labels.csv，统计 phase>=0（即已标注相态）的时间点数量，
        绘制三色柱状图并标注计数与百分比，
        输出到 results/figures/kinetics/phase_distribution.{pdf,png}。

    说明（三阶段生物学意义）：
        - Lag（延迟期）：成核阶段，纤维种子尚未形成，ThT 信号低且变化缓慢。
          该阶段长短是抗聚集药物干预的关键窗口。
        - Growth（生长期）：纤维快速延伸，ThT 信号指数式上升，
          对应单体→纤维的转化主过程。
        - Plateau（平台期）：单体耗尽，体系达到热力学/动力学平衡，
          ThT 信号趋于稳定。
        统计分布有助于判断数据集是否存在类别不平衡（通常 Lag/Plateau 多于 Growth）。
    """
    df = pd.read_csv(str(resolve("data", "processed", "kinetics", "phase_labels.csv")))

    # phase<0 表示未标注/无效样本，统计前先剔除以保证计数准确
    phase_counts = df[df['phase'] >= 0]['phase'].value_counts().sort_index()
    total = phase_counts.sum()

    fig, ax = plt.subplots(figsize=(8, 5))
    # 三色固定映射：蓝-Lag、红-Growth、绿-Plateau，与后续相图配色保持一致
    colors = ['#4878CF', '#D65F5F', '#6ACC65']
    bars = ax.bar(['Lag', 'Growth', 'Plateau'], phase_counts.values, color=colors, alpha=0.8, edgecolor='black', lw=1.5)

    # 在柱顶标注计数与占比，便于直接读数
    for bar, count in zip(bars, phase_counts.values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + total*0.01,
                f'{count}\n({count/total*100:.1f}%)',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_ylabel('Number of Time Points', fontsize=12)
    ax.set_title('Aggregation Phase Distribution', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(resolve("results", "figures", "kinetics", "phase_distribution.pdf")), dpi=300, bbox_inches='tight')
    plt.savefig(str(resolve("results", "figures", "kinetics", "phase_distribution.png")), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved phase_distribution.pdf/.png")


if __name__ == "__main__":
    print("Generating kinetics visualizations...")

    print("\n[1/3] All curves overview...")
    plot_all_curves_overview()

    print("\n[2/3] Sigmoid fitting examples...")
    plot_sigmoid_fits()

    print("\n[3/3] Phase distribution...")
    plot_phase_distribution()

    print("\n✓ All kinetics visualizations complete!")
