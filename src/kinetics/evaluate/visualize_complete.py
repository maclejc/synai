"""动力学完整可视化模块（进阶，依赖训练好的模型）。

本模块基于已训练好的 PhaseClassifier 模型，生成需要模型推理的进阶可视化，
包括：测试集混淆矩阵、不同时刻的浓度-相图、6 个动力学参数的分布直方图。

与 visualize.py 的区别：
    - visualize.py 仅依赖原始数据与拟合参数，属于"数据层"的 EDA；
    - 本模块属于"模型层"的可视化，需加载 results/checkpoints/kinetics/ 下的
      phase_classifier_best.pt 权重，结果反映模型的泛化行为与拟合质量。
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import torch
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from src.kinetics.models.phase_classifier import PhaseClassifier
from src.kinetics.train.train_phase_quick import load_kinetics_config
from src.utils.paths import resolve
from sklearn.metrics import confusion_matrix, classification_report

sns.set_style("whitegrid")

def plot_confusion_matrix():
    """加载训练好的 PhaseClassifier，在测试集上生成混淆矩阵与分类报告。

    功能：
        - 复用与训练阶段一致的测试集划分逻辑（seed=42，8:2 划分，剔除 excluded 曲线），
          对测试集中每个时间点逐样本推理，得到真实/预测标签；
        - 绘制 3×3 混淆矩阵热力图，并输出 classification_report 文本文件。

    输出：
        results/figures/kinetics/confusion_matrix.{pdf,png}
        results/figures/kinetics/classification_report.txt

    说明：
        - 测试集划分必须与训练脚本保持一致（同 seed=42、同 split 比例、同 excluded 过滤），
          否则会用训练样本评估模型，导致指标虚高、评估失真。
        - 逐样本预测而非批量：模型输入是单时间点的 4 维特征
          (asyn, dmps, ratio, t 归一化值)，每个时间点对应一个相态标签，
          逐样本推理逻辑简单且与训练时的样本构造方式一致；
          批量化虽可加速，但需额外整理 batch 张量，对本场景收益有限。
        - 特征归一化系数（40/500/6.67/216.45）为训练时的归一化常数，
          推理时必须复用同一组常数，否则特征尺度不一致会导致预测错误。
    """
    print("Loading model and test data...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载配置（归一化常数、模型结构、划分比例必须与训练时一致）
    kin_cfg = load_kinetics_config()
    norm_cfg = kin_cfg['normalization']
    model_cfg = kin_cfg['model']
    train_cfg = kin_cfg['training']

    model = PhaseClassifier(hidden=model_cfg['hidden_dim'], dropout=model_cfg['dropout']).to(device)
    checkpoint = torch.load(str(resolve("results", "checkpoints", "kinetics", "phase_classifier_best.pt")), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # 推理模式：关闭 dropout 与 BN 的统计更新

    df = pd.read_csv(str(resolve("data", "processed", "kinetics", "phase_labels.csv")))
    meta = pd.read_csv(str(resolve("data", "processed", "kinetics", "all_curves_meta.csv")))

    # 复刻训练时的数据划分：剔除 excluded 曲线 → seed=42 打乱 → 按配置比例训练/测试
    valid_ids = meta[~meta['excluded']]['curve_id'].tolist()
    np.random.seed(42)
    np.random.shuffle(valid_ids)
    split = int(len(valid_ids) * train_cfg['train_split'])
    test_ids = valid_ids[split:]

    # 逐时间点构造推理样本：每条曲线的每个 phase>=0 时间点都是一个独立样本
    test_samples = []
    for cid in test_ids:
        sub = df[df['curve_id'] == cid].copy()
        sub = sub[sub['phase'] >= 0]  # 跳过未标注/无效相态
        for _, row in sub.iterrows():
            # 缺失值统一填充 0.0，避免 NaN 进入模型导致推理异常
            asyn = row.get('asyn_uM', 0.0)
            if pd.isna(asyn):
                asyn = 0.0
            dmps = row.get('dmps_uM', 0.0)
            if pd.isna(dmps):
                dmps = 0.0
            ratio = row.get('ratio_value', 0.0)
            if pd.isna(ratio):
                ratio = 0.0
            t = row['time']
            # 4 维特征：α-Syn、DMPS、ratio、time，按训练时的常数归一化到 [0,1] 附近
            feat = torch.tensor([[
                asyn / norm_cfg['asyn_max_uM'],
                dmps / norm_cfg['dmps_max_uM'],
                ratio / norm_cfg['ratio_max'],
                t / norm_cfg['time_max_hours']
            ]], dtype=torch.float32).to(device)
            test_samples.append((feat, int(row['phase'])))

    print(f"Predicting {len(test_samples)} test samples...")
    all_preds = []
    all_labels = []
    with torch.no_grad():  # 推理阶段无需计算梯度，节省显存与时间
        for feat, label in test_samples:
            logits, _ = model(feat)
            pred = logits.argmax(dim=1).item()  # 取 logits 最大值索引作为预测相态
            all_preds.append(pred)
            all_labels.append(label)

    cm = confusion_matrix(all_labels, all_preds)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Lag', 'Growth', 'Plateau'],
                yticklabels=['Lag', 'Growth', 'Plateau'],
                ax=ax, annot_kws={'fontsize': 14})

    ax.set_xlabel('Predicted Phase', fontsize=13)
    ax.set_ylabel('True Phase', fontsize=13)
    ax.set_title('Confusion Matrix - Phase Classification', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(str(resolve("results", "figures", "kinetics", "confusion_matrix.pdf")), dpi=300, bbox_inches='tight')
    plt.savefig(str(resolve("results", "figures", "kinetics", "confusion_matrix.png")), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved confusion_matrix.pdf/.png")

    # 额外保存分类报告（precision/recall/F1），便于定量评估各类别表现
    report = classification_report(all_labels, all_preds, target_names=['Lag', 'Growth', 'Plateau'])
    with open(str(resolve("results", "figures", "kinetics", "classification_report.txt")), 'w', encoding='utf-8') as f:
        f.write(report)
    print("\n" + report)


def plot_phase_diagram():
    """绘制不同时刻下 (α-Syn, DMPS) 浓度平面上的相态分布图（相图）。

    功能：
        - 在 α-Syn∈[5,40]μM × DMPS∈[100,500]μM 的浓度网格上，
          固定 4 个时间点（10/50/100/150 h），用模型预测每个网格点的相态；
        - 以三色填充等高线（contourf）展示相态边界，得到 2×2 相图。

    输出：
        results/figures/kinetics/phase_diagram.{pdf,png}

    说明：
        - 相图意义：直观展示"在何种浓度组合下体系处于 Lag/Growth/Plateau"，
          揭示浓度对聚集进程的调控规律（如高 α-Syn 加快进入 Growth），
          是药物筛选与机理分析的重要参考。
        - 固定 4 个时间点（10/50/100/150h）：分别代表早期成核、
          生长加速、生长中后期、接近平台四个典型阶段，
          用 2×2 子图呈现"相态随时间演化"的过程；选取离散时间点
          而非连续 3D 体素，兼顾信息量与可读性。
        - meshgrid 作用：将一维的 asyn_vals、dmps_vals 笛卡尔积扩展为
          50×50 的二维网格 A、D，便于批量送入模型并 reshape 回 2D 作图。
        - ListedColormap 三色：蓝(#4878CF)=Lag、红(#D65F5F)=Growth、
          绿(#6ACC65)=Plateau，与 phase_distribution 配色保持一致，
          便于跨图对比；levels=[-0.5,0.5,1.5,2.5] 将整数相态映射到对应色带。
        - ratio 特征由 A/D 计算，保持与训练时一致的输入构造方式。
    """
    print("\nGenerating phase diagrams...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载配置（归一化常数与模型结构必须与训练时一致）
    kin_cfg = load_kinetics_config()
    norm_cfg = kin_cfg['normalization']
    model_cfg = kin_cfg['model']

    model = PhaseClassifier(hidden=model_cfg['hidden_dim'], dropout=model_cfg['dropout']).to(device)
    checkpoint = torch.load(str(resolve("results", "checkpoints", "kinetics", "phase_classifier_best.pt")), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    from matplotlib.colors import ListedColormap

    # 4 个时间点覆盖成核→生长→平台的典型演化阶段
    t_values = [10, 50, 100, 150]
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    # 浓度采样范围与训练数据分布对齐：α-Syn 5-40μM，DMPS 100-500μM
    asyn_vals = np.linspace(5, 40, 50)
    dmps_vals = np.linspace(100, 500, 50)
    # meshgrid：构建 50×50 浓度网格，A/D 分别为 α-Syn 与 DMPS 的二维坐标矩阵
    A, D = np.meshgrid(asyn_vals, dmps_vals)

    for idx, t_fixed in enumerate(t_values):
        ax = axes[idx]

        # 将网格展平为 2500 个样本，按训练时的归一化常数构造特征
        # ratio = α-Syn / DMPS，时间列用固定值广播
        feats = torch.tensor(np.column_stack([
            A.ravel() / norm_cfg['asyn_max_uM'],
            D.ravel() / norm_cfg['dmps_max_uM'],
            (A.ravel() / D.ravel()) / norm_cfg['ratio_max'],
            np.full(A.size, t_fixed / norm_cfg['time_max_hours'])
        ]), dtype=torch.float32).to(device)

        with torch.no_grad():
            logits, _ = model(feats)
            # 预测后 reshape 回 50×50 以匹配网格作图
            phases = logits.argmax(dim=1).cpu().numpy().reshape(50, 50)

        # 三色离散 colormap：蓝-Lag、红-Growth、绿-Plateau
        cmap = ListedColormap(['#4878CF', '#D65F5F', '#6ACC65'])
        # levels 把整数相态 0/1/2 映射到对应色带区间
        im = ax.contourf(A, D, phases, levels=[-0.5, 0.5, 1.5, 2.5],
                          cmap=cmap, alpha=0.8)

        ax.set_xlabel('α-Syn concentration (μM)', fontsize=11)
        ax.set_ylabel('DMPS concentration (μM)', fontsize=11)
        ax.set_title(f'Phase Diagram at t = {t_fixed:.0f} hours', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)

        cbar = plt.colorbar(im, ax=ax, ticks=[0, 1, 2])
        cbar.set_label('Phase', fontsize=10)
        cbar.ax.set_yticklabels(['Lag', 'Growth', 'Plateau'], fontsize=9)

    plt.tight_layout()
    plt.savefig(str(resolve("results", "figures", "kinetics", "phase_diagram.pdf")), dpi=300, bbox_inches='tight')
    plt.savefig(str(resolve("results", "figures", "kinetics", "phase_diagram.png")), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved phase_diagram.pdf/.png")


def plot_kinetic_params_distribution():
    """绘制 6 个 Sigmoid 动力学拟合参数的分布直方图（仅 good 质量）。

    功能：
        读取 kinetic_params.csv，筛选 fit_quality=='good' 的曲线，
        对 6 个动力学参数分别绘制直方图并标注均值/中位数，
        输出到 results/figures/kinetics/kinetic_params_distribution.{pdf,png}。

    说明（6 个参数物理含义）：
        - F_min      起始基线荧光，反映成核前的本底 ThT 信号
        - F_max      平台期荧光，反映最终纤维总量（聚合度上限）
        - k          表观聚合速率常数（1/h），越大表示纤维延伸越快
        - t_half     半数荧光时间点，对应生长中点（衡量聚合速度的整体指标）
        - t_lag      延迟期结束时间，对应成核完成、纤维开始快速生长
        - t_plateau  平台期开始时间，对应聚合接近完成、单体耗尽
    为什么只看 fit_quality=='good'：
        拟合质量差（poor/failed）的曲线，其参数不可靠（如 k、t_lag 可能发散），
        纳入分布会引入伪 outliers、扭曲均值与方差，使分布失去统计意义。
    """
    print("\nPlotting kinetic parameters distribution...")
    params = pd.read_csv(str(resolve("data", "processed", "kinetics", "kinetic_params.csv")))
    # 仅保留拟合质量为 good 的曲线，保证分布统计的可靠性
    good_params = params[params['fit_quality'] == 'good']

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    # 6 个参数依次对应 Sigmoid 模型的 4 个拟合参数 + 2 个派生时间点
    params_to_plot = ['F_min', 'F_max', 'k', 't_half', 't_lag', 't_plateau']
    labels = ['F_min (baseline)', 'F_max (plateau)', 'k (rate, 1/h)',
              't_half (hours)', 't_lag (hours)', 't_plateau (hours)']

    for idx, (param, label) in enumerate(zip(params_to_plot, labels)):
        ax = axes[idx]
        data = good_params[param].dropna()  # 剔除缺失值，避免 hist 报错

        ax.hist(data, bins=20, color='steelblue', alpha=0.7, edgecolor='black')
        # 同时标注均值（红）与中位数（绿），便于判断分布偏态
        ax.axvline(data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean={data.mean():.2f}')
        ax.axvline(data.median(), color='green', linestyle='--', linewidth=2, label=f'Median={data.median():.2f}')

        ax.set_xlabel(label, fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.set_title(f'{param} Distribution', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(str(resolve("results", "figures", "kinetics", "kinetic_params_distribution.pdf")), dpi=300, bbox_inches='tight')
    plt.savefig(str(resolve("results", "figures", "kinetics", "kinetic_params_distribution.png")), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved kinetic_params_distribution.pdf/.png")


if __name__ == "__main__":
    print("Generating complete kinetics visualizations...")

    plot_confusion_matrix()

    plot_phase_diagram()

    plot_kinetic_params_distribution()

    print("\n✓ All complete visualizations generated!")
