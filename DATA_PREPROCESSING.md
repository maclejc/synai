# 2. 数据分析

广义的数据分析包括数据采集和数据分析两个环节，其中数据采集是数据分析的基础和前提。本章从数据来源、数据规模、数据预处理和数据特征描述四个方面介绍本研究所使用的数据情况。

## 2.1 数据来源

本研究所用数据均为二手数据，来自四个公开数据库与学术文献，未涉及自主实验测量。各数据集的获取方式与获取条件如表 2.1 所示。

**表 2.1 数据来源**

| 数据集 | 获取方式 | 获取条件 | 数据形式 |
|---|---|---|---|
| ChEMBL v34 | ChEMBL REST API | 靶点 CHEMBL6152；活性类型 ∈ {IC50, Ki, Kd, Inhibition}；pChEMBL 非空 | JSON → CSV |
| B3DB | 公开基准下载 | 完整数据集 | TSV |
| AlphaFold DB | EMBL-EBI 下载 | UniProt P37840 | PDB / JSON |
| Stevenson 2025 (PNAS) | 文献附件 | 原始实验数据 | Excel |

化合物活性数据来源于 ChEMBL v34 数据库（EMBL-EBI），靶点为人源 α-Synuclein（ChEMBL ID: CHEMBL6152），通过 REST API 检索 IC50、Ki、Kd、Inhibition 四类活性记录。BBB 通透性数据来源于 B3DB 公开基准，包含 logBB 实测值与 BBB 分类标签。靶点蛋白质结构数据来源于 AlphaFold 蛋白质结构数据库（UniProt ID: P37840），提取 pLDDT、PAE 及 IUPred2A 无序倾向特征，并使用 ESM-2 语言模型提取残基嵌入。聚集动力学数据来源于 Stevenson 等（2025, PNAS）的文献附件，包含 ThT 荧光时间曲线的原始测量数据。

---

## 2.2 数据规模

各数据集的样本规模与划分方式如表 2.2 所示。

**表 2.2 数据规模与划分**

| 数据集 | 总样本 | 训练集 | 验证集 | 测试集 | 划分方式 |
|---|---|---|---|---|---|
| ChEMBL v34 | 357 化合物 | 285 | 37 | 37 | 分层抽样，种子 42 |
| B3DB | 7,699 化合物 | 6,159 | — | 1,541 | 分层抽样，种子 42 |
| AlphaFold DB | 140 残基 | — | — | — | 固定输入，无划分 |
| Stevenson 2025 | 86 条曲线 | ~69 | — | ~17 | 按曲线划分 |

ChEMBL 活性数据与 B3DB 通透性数据均采用分层抽样以确保训练/测试集中正负样本比例一致。AlphaFold 蛋白质结构数据作为固定先验输入，对所有样本共享，无需划分。ThT 动力学数据按曲线级别划分训练集与测试集，避免同一曲线的时间点同时出现在训练集和测试集中造成信息泄漏。

---

## 2.3 数据预处理

### 2.3.1 化合物数据预处理

化合物数据（ChEMBL 与 B3DB）经过统一的标准化流程，包括 SMILES 归一化、缺失值过滤、去重、标签二值化和描述符计算五个步骤。ChEMBL 数据以 pChEMBL ≥ 6.0（对应 IC50 ≤ 1 μM）作为活性判定阈值，B3DB 数据以 BBB+ / BBB- 标签直接二值化。两数据集均计算 10 维 RDKit 分子描述符用于化学空间分析。预处理流程与关键参数如表 2.3 所示。

**表 2.3 化合物数据预处理流程**

| 步骤 | ChEMBL | B3DB |
|---|---|---|
| SMILES 标准化 | 去盐、电荷中和、Sanitization、原子数过滤（3–100） | 同左 |
| 缺失值过滤 | 去除 SMILES 或 pChEMBL 缺失记录 | 去除 SMILES 缺失记录 |
| 去重 | 按 pChEMBL 降序保留最强活性记录 | — |
| 二值化 | pChEMBL ≥ 6.0 → 活性(1) | BBB+ → 1 |
| 描述符 | 10 维 RDKit | 同左 |

### 2.3.2 蛋白质特征提取

针对 α-Synuclein 140 残基序列，预计算四组特征构成多模态蛋白质编码器的三路输入。各特征的来源、维度与编码方式如表 2.4 所示。

**表 2.4 蛋白质特征提取**

| 模态 | 特征 | 维度 | 来源 | 编码输出 |
|---|---|---|---|---|
| 序列 | ESM-2 残基嵌入 | 140 × *d* | ESM-2 语言模型 | Conv1d → 256 维 |
| 构象 | pLDDT | 140 | AlphaFold2 | MLP → 64 维 |
| 构象 | PAE | 140 × 140 | AlphaFold2 | MLP → 64 维 |
| 理化 | 无序倾向 | 140 | IUPred2A | MLP → 64 维 |

构象模态将 pLDDT 与 PAE 的编码结果拼接为 128 维；理化模态额外整合 Kyte-Doolittle 疏水性、10 残基窗口电荷分布和 20 维氨基酸组成（共 314 维输入）。三路特征经 4 头跨模态注意力融合为 256 维蛋白质表征。

### 2.3.3 ThT 动力学数据预处理

ThT 动力学数据经过四阶段预处理，包括数据解析、归一化、4PL 拟合和相位标注。各阶段的操作与关键参数如表 2.5 所示。

**表 2.5 ThT 动力学数据预处理流程**

| 阶段 | 操作 | 关键参数 |
|---|---|---|
| A. 数据解析 | Excel 两工作表 → 长格式，异常标记 | DMPS / DMPS_DMPC |
| B. 归一化 | 逐曲线 min-max 缩放至 [0,1] | ε = 10⁻⁸ |
| C. 4PL 拟合 | Savitzky-Golay 平滑 + 非线性最小二乘 | 窗口 51，3 阶多项式 |
| D. 相位标注 | 按 t_lag / t_plateau 划分三阶段 | R² ≥ 0.85 为良好 |

归一化采用逐曲线 min-max 缩放：

$$\text{ThT}_{\text{norm}} = \frac{\text{ThT} - \text{ThT}_{\min}}{\text{ThT}_{\max} - \text{ThT}_{\min} + \varepsilon}$$

4PL 拟合采用四参数 Logistic Sigmoid 模型：

$$\text{ThT}(t) = F_{\min} + \frac{F_{\max} - F_{\min}}{1 + \exp(-k \cdot (t - t_{\text{half}}))}$$

相变时间由拟合参数推导：$t_{\text{lag}} = t_{\text{half}} - 2/k$，$t_{\text{plateau}} = t_{\text{half}} + 2/k$。相位标注根据拟合质量选用不同规则（表 2.6）。

**表 2.6 相位标注规则**

| 拟合质量 | Lag (0) | Growth (1) | Plateau (2) |
|---|---|---|---|
| 良好（R² ≥ 0.85） | $t < t_{\text{lag}}$ | $t_{\text{lag}} \leq t < t_{\text{plateau}}$ | $t \geq t_{\text{plateau}}$ |
| 较差（R² < 0.85） | ThT_norm < 0.05 | 0.05 ≤ ThT_norm < 0.85 | ThT_norm ≥ 0.85 |

---

## 2.4 数据特征描述

### 2.4.1 化学空间分布

ChEMBL 化合物的化学空间分布如图 2A 所示（基于分子指纹的 PCA 投影，按活性标签着色），10 维 RDKit 描述符的分布如图 2B 所示。整体来看，活性与非活性分子在化学空间中存在部分重叠，但活性分子倾向于聚集在特定区域，表明分子结构特征对活性预测具有区分能力。

### 2.4.2 动力学曲线特征

86 条 ThT 曲线的整体形态如图 2C 所示，典型 4PL 拟合结果如图 2D 所示。拟合优度整体较高，拟合质量良好的曲线占比超过 99%。相位分布如图 2E 所示，三个相位（Lag、Growth、Plateau）的样本数量存在不平衡，其中 Plateau 相位样本最多，Growth 相位样本最少。动力学参数（t_lag、t_plateau、k、t_half）的分布如图 2F 所示，反映出不同实验条件下聚集动力学的显著差异。

### 2.4.3 蛋白质特征概览

α-Synuclein 蛋白质特征的多模态概览如图 2G 所示，包括 ESM-2 嵌入的 t-SNE 投影、pLDDT 沿序列的分布、PAE 矩阵热图以及 IUPred 无序倾向曲线。pLDDT 值整体偏低且波动较大，与 α-Synuclein 作为天然无序蛋白（IDP）的生物学特性一致；PAE 矩阵显示残基间预测误差普遍较高，进一步印证了其高度柔性特征。

---

## 2.5 参考文献

1. Mendez D, et al. ChEMBL: towards direct deposition of bioassay data. *Nucleic Acids Res*. 2019;47(D1):D930-D940.
2. Meng F, et al. B3DB: A Blood-Brain Barrier Database. *J Chem Inf Model*. 2021.
3. Varadi M, et al. AlphaFold Protein Structure Database. *Nucleic Acids Res*. 2022;50(D1):D439-D444.
4. Lin Z, et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*. 2023;379(6637):1123-1130.
5. Stevenson et al. 2025. *Proc Natl Acad Sci*.（待补充完整引用。）
