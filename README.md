# αSynAI — α-突触核蛋白聚集抑制剂智能筛选系统

面向帕金森病药物研发的 AI 驱动平台，同时预测 α-Syn 聚集抑制活性与血脑屏障（BBB）穿透性，并提供条件生成网络设计双达标候选分子。

---

## 项目概览

本项目集成三大创新模块：

| 模块 | 核心方法 | 关键指标 |
|------|---------|---------|
| **多模态蛋白表示** | ESM-2 序列 + AlphaFold2 pLDDT/PAE 构象 + 理化性质，4 头跨模态注意力融合 | 多模态 AUROC 显著优于单模态 |
| **聚集动力学相态分类** | 4PL Sigmoid 拟合 + 残差 MLP 分类器，从 86 条 ThT 曲线自动提取三相标签 | 分类精度 **97%**，加权 F1 = 0.97 |
| **BBB 联合优化与分子生成** | 对抗性屏障损失联合训练 + WGAN-GP 条件生成网络 | Dual-Sat Rate **33.3%**；CGAN Top-1 Tanimoto **0.609** |

**数据规模**：

- ChEMBL α-Syn 抑制剂数据集：**356 个化合物**
- B3DB 血脑屏障数据集：**5,480 个化合物**
- ThT 聚集动力学数据：**86 条**曲线，生成 **16,775 个**三相标签样本
- AlphaFold2 蛋白结构：α-Syn（UniProt P37840），140 个氨基酸

---

## 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit 仪表盘 (app.py)              │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐   │
│  │单分子预测│ │批量筛选  │ │化学空间  │ │CGAN生成  │   │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘   │
├───────┼────────────┼────────────┼────────────┼──────────┤
│       ▼            ▼            ▼            ▼          │
│  ┌─────────────────────────────────────────────────┐    │
│  │          分子活性预测模型 (MGAT+GraphSAGE)        │    │
│  │   Baseline / Multi-Modal / +BBB 联合训练         │    │
│  └─────────────────────────────────────────────────┘    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │ESM-2 序列    │  │AF2 构象特征  │  │理化性质      │  │
│  │(8M params)   │  │pLDDT + PAE   │  │无序/疏水/电荷│  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │BBB 预测器    │  │CGAN 生成器   │  │动力学相分类器│  │
│  │(GAT)         │  │(WGAN-GP)     │  │(残差 MLP)    │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
└─────────────────────────────────────────────────────────┘
```

---

## 项目结构

```
project/
├── app.py                          # Streamlit 交互式仪表盘
├── configs/
│   └── config.yaml                 # 全局配置（超参数、路径、模型架构）
├── data/
│   ├── raw/                        # 原始数据（ChEMBL/B3DB/AlphaFold/动力学）
│   └── processed/                  # 预处理后数据（分子图、蛋白特征、数据集划分）
├── results/
│   ├── checkpoints/                # 模型权重
│   ├── figures/                    # 可视化图表（PDF + PNG）
│   ├── logs/                       # 训练日志
│   ├── tables/                     # 评估指标表
│   └── predictions/                # 预测结果
├── src/
│   ├── data/                       # 数据下载、预处理、图构建、数据集
│   ├── models/                     # 模型定义（baseline/multimodal/bbb_gat/cgan）
│   ├── train/                      # 训练脚本
│   ├── evaluate/                   # 评估与可视化
│   ├── kinetics/                   # 聚集动力学模块（Sigmoid 拟合、相分类）
│   ├── losses/                     # 损失函数（Focal/对抗性屏障损失）
│   ├── utils/                      # 工具（路径解析、日志、种子、检查点）
│   └── inference.py                # 推理接口
├── requirements.txt
├── paper_outline.md                # 论文大纲
└── 启动命令.md                      # 启动命令与图表说明
```

---

## 环境安装

### 依赖

```bash
# 创建并激活 conda 环境
conda create -n project python=3.10 -y
conda activate project
```

### PyTorch（根据 CUDA 版本选择）

```bash
# CUDA 11.8
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
```

### PyTorch Geometric

```bash
pip install torch-geometric==2.4.0
pip install pyg-lib torch-scatter torch-sparse torch-cluster --extra-index-url https://data.pyg.org/whl/torch-2.1.0+cu118.html
```

### 其余依赖

```bash
pip install -r requirements.txt
```

### Windows 特殊说明

- 若遇到 AppLocker/SmartScreen 阻止 RDKit DLL 加载，需将依赖安装到用户可写目录（如 `%LOCALAPPDATA%`）
- 设置 `PYTHONPATH` 指向自定义包安装路径

---

## 快速开始

### 1. 数据准备

```bash
python src/data/download.py        # 下载原始数据
python src/data/preprocess.py      # 预处理（分子图构建、蛋白特征提取、数据集划分）
```

### 2. 模型训练

```bash
# 基线模型 (MGAT+GraphSAGE)
python src/train/train_baseline.py

# 多模态融合模型
python src/train/train_multimodal.py

# BBB 预测模型
python src/train/train_bbb.py

# 联合 BBB 训练
python src/train/train_joint_bbb.py                    # Baseline+BBB
python src/train/train_joint_bbb.py --use_multimodal   # Multi-Modal+BBB

# CGAN 分子生成器
python src/train/train_cgan.py

# 动力学相分类器
python src/kinetics/train/train_phase_quick.py
```

### 3. 评估与可视化

```bash
# 四模型对比（ROC/PR/EF/柱状图）
python src/evaluate/visualize.py

# 跨模态注意力可视化
python src/evaluate/visualize_attention.py

# 化学空间可视化（UMAP + RDKit，完整版）
python src/evaluate/visualize_chemical_space.py

# 化学空间可视化（PCA，无需 RDKit 的轻量替代）
python src/evaluate/visualize_chemical_space_simple.py

# 动力学 EDA 可视化
python src/kinetics/evaluate/visualize.py

# 动力学进阶可视化（混淆矩阵/相图/参数分布）
python src/kinetics/evaluate/visualize_complete.py
```

### 4. 启动交互式仪表盘

```bash
streamlit run app.py
```

浏览器访问 `http://localhost:8501`，包含 5 个功能 Tab：

| Tab | 功能 |
|-----|------|
| 🔬 Single Molecule | 单分子活性预测 + BBB 通透性预测 |
| 📋 Batch Screening | 批量虚拟筛选与排序 |
| 🗺️ Chemical Space | 化学空间 UMAP/PCA 可视化 |
| 🎨 CGAN Generator | 条件分子生成 |
| 📖 About | 项目说明与模型介绍 |

---

## 生成图表

所有图表输出到 `results/figures/`，同时保存 PDF（300dpi）和 PNG 两种格式。

### 模型对比

| 图表 | 说明 |
|------|------|
| `roc_pr_comparison` | ROC + PR 曲线，对比四模型整体判别能力 |
| `enrichment_factors` | 富集因子(EF)曲线，衡量 Top-K 虚拟筛选能力 |
| `metrics_barplot` | AUROC / AUPRC / EF@1% 三指标柱状对比 |

### 跨模态注意力

| 图表 | 说明 |
|------|------|
| `attention_heatmap_avg` | 平均 3×3 注意力矩阵热图 |
| `attention_heatmap_per_head` | 4 个注意力头的分头热图 |
| `attention_modal_importance` | 三模态（序列/构象/理化）相对重要性柱状图 |

### 化学空间

| 图表 | 说明 |
|------|------|
| `umap_activity` | 按活性着色的 UMAP 化学空间 |
| `umap_mw` / `umap_logp` | 按分子量/亲脂性着色的 UMAP |
| `umap_dual_satisfaction` | 活性+BBB 双条件联合着色 |
| `descriptor_distributions` | 6 个理化描述符 violin 分布对比 |

### 动力学

| 图表 | 说明 |
|------|------|
| `eda_all_curves` | 所有 ThT 荧光曲线总览 |
| `sigmoid_fitting_examples` | 4PL Sigmoid 拟合示例（4 条曲线） |
| `phase_distribution` | 三阶段（Lag/Growth/Plateau）分布统计 |
| `confusion_matrix` | PhaseClassifier 混淆矩阵 |
| `phase_diagram` | 浓度-相态相图 |
| `kinetic_params_distribution` | 6 个动力学参数分布直方图 |

---

## 评估指标

| 指标 | 说明 |
|------|------|
| AUROC | ROC 曲线下面积，衡量整体判别能力 |
| AUPRC | PR 曲线下面积，不平衡数据下更敏感 |
| EF@1%/5%/10% | 富集因子，虚拟筛选核心指标 |
| Dual-Sat Rate | 活性+BBB 同时达标率 |
| Tanimoto Similarity | 生成分子与已知活性分子的结构相似度 |

---

## 配置说明

所有超参数集中在 [configs/config.yaml](configs/config.yaml) 中管理，包括：

- **数据路径**与预处理阈值
- **分子图特征**维度（节点 65 维，边 10 维）
- **模型架构**（基线/多模态/BBB/CGAN 各模块隐藏层维度、层数、注意力头数）
- **训练超参数**（学习率、批次大小、早停耐心、调度器）
- **损失函数权重**（Focal γ/α、对抗性 α/β/γ）
- **动力学相分类器**（归一化常数、欠采样策略、类别权重）
- **评估指标**与 bootstrap 置信区间

---

## 技术栈

| 类别 | 工具 |
|------|------|
| 深度学习 | PyTorch 2.1, PyTorch Geometric 2.4 |
| 分子处理 | RDKit, Biopython |
| 蛋白语言模型 | ESM-2 (fair-esm), HuggingFace Transformers |
| 科学计算 | NumPy, SciPy, Pandas, scikit-learn |
| 可视化 | Matplotlib, Seaborn, UMAP |
| 交互界面 | Streamlit |
| 可解释性 | Captum (GNNExplainer) |
