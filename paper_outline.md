# 论文大纲：αSynAI 多模态 AI 药物筛选平台

---

## 摘要 (Abstract)

- **背景**：α-突触核蛋白（α-Syn）异常聚集是帕金森病的核心病理机制
- **目标**：构建 AI 驱动的筛选平台，同时预测 α-Syn 聚集抑制活性与血脑屏障（BBB）穿透性
- **三大创新**：
  1. 多模态蛋白表示：融合 ESM-2 序列嵌入、AlphaFold2 构象特征和理化性质，经 4 头跨模态注意力融合
  2. 聚集动力学研究：基于 4PL Sigmoid + Savitzky-Golay 平滑从 86 条 ThT 曲线提取三相标签，残差 MLP 分类器精度达 97%
  3. BBB 联合优化：对抗性屏障损失联合训练活性+BBB 预测器，WGAN-GP CGAN 生成 BBB 可穿透候选分子
- **核心结果**：MM+BBB 联合模型 AUROC = 0.883，Dual-Sat 33.3%，CGAN Top-1 Tanimoto 平均 0.609
- **关键词**：α-Synuclein 聚集；多模态深度学习；跨模态注意力；血脑屏障；条件生成对抗网络；药物筛选

---

## 1. Introduction

### 1.1 帕金森病与 α-Syn 聚集
- PD 病理特征：黑质多巴胺能神经元丢失 + α-Syn 异常聚集
- α-Syn 纤维化机制：成核-延伸（初级成核、次级成核、纤维延伸）
- 现有治疗瓶颈：
  - α-Syn 缺乏明确药物结合口袋
  - BBB 穿透性要求严格（98% 小分子无法入脑）
  - 聚集过程涉及多时间尺度，体外筛选通量有限

### 1.2 人工智能在药物发现中的应用
- 分子表示学习：SMILES/RNN → 分子图/GNN → 分子指纹
- 蛋白-配体相互作用预测：从分子对接到深度学习联合编码
- 生成式分子设计：VAE → GAN → Diffusion，从"筛选"到"设计"的范式转变

### 1.3 三大核心挑战
1. 蛋白表示的多模态融合（IDP 多构象集合的表示）
2. 聚集动力学的相态建模（Lag/Growth/Plateau 三相）
3. 血脑屏障穿透性的联合优化（活性+BBB 双约束）

### 1.4 本研究贡献（三大创新）
- **创新一**：多模态蛋白表示与跨模态注意力融合（3 分支编码器 + 4 头 CMA）
- **创新二**：基于 4PL Sigmoid 拟合的聚集动力学相态分类（16,775 标注样本 → PhaseClassifier 97%）
- **创新三**：WGAN-GP CGAN 与 BBB 联合优化（Adversarial Barrier Loss + 条件生成）
- 集成于 Streamlit 交互式平台（5 个功能 Tab）

> **建议图表**：Fig. 1 — 系统总览图（三模块 → 五 Tab）

---

## 2. Related Work

### 2.1 蛋白表示学习
- 2.1.1 序列表示：AAC/PseAAC → CNN/RNN → Transformer（ESM-2、ProtBERT、MSA-Transformer）
- 2.1.2 构象表示：接触图/二面角 → SchNet/DimeNet → AlphaFold2 pLDDT/PAE
- 2.1.3 多模态融合：Concat/Bilinear → Cross-Modal Attention → Perceiver
- 2.1.4 局限与本项目立场："小预训练 + 浅层注意力 + 强可解释性"

### 2.2 蛋白聚集动力学研究
- 2.2.1 ThT 荧光实验：原理、实验范式、噪声来源
- 2.2.2 Sigmoid 曲线拟合：4PL vs 5PL vs Gompertz vs Hill vs Boltzmann
- 2.2.3 相态分类：基于导数 / 基于 Sigmoid 参数 / 基于聚类 / 基于机器学习
- 2.2.4 局限与本项目立场："4PL 拟合 → 硬规则标注 → PhaseClassifier 学习"

### 2.3 BBB 穿透性预测
- 2.3.1 经典 ML：Lipinski/Clark 规则 → RF/SVM → XGBoost
- 2.3.2 深度学习：ECFP+MLP → GNN（GCN/GAT/AttentiveFP）→ Transformer（MolBERT/ChemBERTa）
- 2.3.3 联合优化：多任务学习 → 对抗损失 → 约束优化（Adversarial Barrier Loss）
- 2.3.4 数据集：B3DB（7,807 化合物）、评估协议（Scaffold/Random/Time split）
- 2.3.5 局限与本项目立场："GATv2 + Adversarial Barrier"

### 2.4 生成式分子设计
- 2.4.1 SMILES-based 生成：Char-RNN → GrammarVAE → ChemGPT/MolT5
- 2.4.2 Graph-based 生成：JT-VAE → GraphAF/MoFlow → Diffusion（GraphDiff/DiffuMol/TargetDiff）
- 2.4.3 条件生成：CGAN → RL（REINVENT）→ Classifier Guidance
- 2.4.4 局限与本项目立场："生成指纹 + 检索 SMILES"的实用解

---

## 3. Materials and Methods

### 3.1 数据集
- 3.1.1 ChEMBL α-Syn 抑制剂数据集（CHEMBL6152，356 个化合物，pChEMBL ≥ 6.5）
- 3.1.2 B3DB 血脑屏障数据集（清洗后 5,480 条，BBB+ 3,012 / BBB- 2,468）
- 3.1.3 AlphaFold2 蛋白结构数据（P37840，140 aa，ESM-2 嵌入 + pLDDT + PAE + 无序性）
- 3.1.4 ThT 聚集动力学曲线（86 条，64 种条件组合，16,775 标注点）

> **建议表格**：Table 1 — 数据集统计

### 3.2 创新点一：多模态蛋白表示
- 3.2.1 序列分支：ESM-2 t6_8M_UR50D → Linear(640→1024) → Conv1d → AdaptiveAvgPool → (1, 256)
- 3.2.2 构象分支：pLDDT 编码器 (140→64) + PAE 编码器 (19600→64) → concat → (128)
- 3.2.3 理化特征分支：无序性(140) + 疏水性(140) + 电荷(14) + AA 组成(20) = 314 维 → (64)
- 3.2.4 跨模态注意力融合：3 token × 256 维 → 4 头 MultiheadAttention → 3×3 注意力矩阵 → FFN → (256)

> **建议图表**：Fig. 2 — 多模态融合架构图

### 3.3 基线模型：M-GAT-GraphSAGE
- 3.3.1 分子图构建：节点 41 维 + 边 12 维
- 3.3.2 双分支编码器：GAT（3 层, [64,128,256], 4 heads）+ GraphSAGE（3 层, [128,256,512]）
- 3.3.3 全局池化 + 分类器：global_mean_pool → concat(1024) → MLP(512→256→1)
- 3.3.4 Focal Loss（γ=2.0, α=0.75）
- 3.3.5 训练配置：AdamW, lr=1e-3, CosineAnnealing, 200 epochs, 早停 patience=20

### 3.4 创新点二：聚集动力学建模
- 3.4.1 Savitzky-Golay 平滑（window=51, polyorder=3）
- 3.4.2 4PL Sigmoid 拟合：F(t) = F_min + (F_max - F_min) / (1 + exp(-k(t - t_half)))
- 3.4.3 相态标签自动标注：t < t_lag → Lag, t ∈ [t_lag, t_plateau] → Growth, t > t_plateau → Plateau
- 3.4.4 残差 MLP 分类器：输入(4) → 128(LayerNorm+残差) → 128 → 双输出（3 类 phase + t_lag/t_plateau 回归）
  - 损失：Focal CE + 0.3 · MSE，class_weights=[1.0, 2.5, 1.0]

> **建议图表**：Fig. 3 — 动力学建模流程图

### 3.5 创新点三：BBB 联合优化
- 3.5.1 BBB 穿透性预测器：GATv2（3 层, 4 heads）→ global_mean_pool → MLP → Sigmoid
- 3.5.2 对抗性屏障损失：L = α·L_act + β·L_bbb + γ·L_constraint（α=1.0, β=0.5, γ=0.5, τ=0.5）
- 3.5.3 WGAN-GP 条件生成器：
  - Generator: z(128) + c(2) → [256, 512, 1024] → 2048-dim ECFP4
  - Discriminator: fp(2048) + c(2) → [1024, 512, 256] → 1
  - 训练：Wasserstein + λ_gp=10 + n_critic=2 + L1 稀疏度约束 λ=1.0
- 3.5.4 分子检索与验证：Top-K Tanimoto 最近邻 → 真实 SMILES

> **建议图表**：Fig. 4 — CGAN 生成流程图

### 3.6 统计分析与实现细节
- 3.6.1 评估指标：AUROC、AUPRC、EF@X%、BEDROC、Dual-Sat Rate
- 3.6.2 统计检验：DeLong Test + Bootstrap 95% CI
- 3.6.3 实现细节：Python 3.10, PyTorch 2.1.0, PyG 2.4.0, RTX 3090

---

## 4. Results

### 4.1 活性预测性能对比
- Baseline AUROC 0.950 > MM+BBB 0.883 > Multi-Modal 0.866
- MM+BBB Dual-Sat Rate 33.3%（vs Baseline 22.0%，+11.3pp）
- DeLong p=0.388（差异不显著）

> **建议图表**：Fig. 5a — ROC 曲线对比 | **Table 2** — 三模型性能对比

### 4.2 Sigmoid 拟合质量
- 86 条曲线平均 R² = 0.996，t_half 呈双峰分布

> **建议图表**：Fig. 3a — 6 条代表性拟合示例

### 4.3 相位分类性能
- 总准确率 97%，加权 F1 = 0.97
- Lag Recall=0.92, Growth Recall=0.99, Plateau Recall=0.97

> **建议图表**：Fig. 5b — 混淆矩阵 | **Table 3** — 分类报告

### 4.4 BBB 穿透性预测性能
- GATv2 AUROC 0.952, AUPRC 0.967, Accuracy 0.891

> **建议图表**：Fig. 5c — BBB 预测 ROC | **Table 4**

### 4.5 联合优化效果
- 对抗性屏障损失 vs 简单加权 vs 独立训练：Dual-Sat 33.3% vs 26.5% vs 22.0%

> **建议图表**：Fig. 6 — 训练曲线

### 4.6 CGAN 生成质量
- Top-1 Tanimoto Mean=0.609, Max=0.879
- Bit 密度 0.028（vs 真实 0.18，模式坍缩仍有残留）

> **建议图表**：Fig. 7 — 生成案例

### 4.7 Cross-Modal Attention 可视化
- 序列→构象注意力最高（0.45），理化分支相对独立（自注意力 0.40）

> **建议图表**：Fig. 8 — 注意力热力图

### 4.8 案例研究
- Caffeine / Aspirin / Fasudil：预测结果与已知药理学一致

> **建议图表**：Fig. 9 — 案例分子结构与预测结果

---

## 5. Discussion

### 5.1 创新点解读
- 5.1.1 多模态融合降低活性 AUROC 的原因（数据量不足 / 蛋白噪声 / 注意力局限）
- 5.1.2 跨模态注意力的物理意义（序列→构象权重最高，符合"序列决定结构"）
- 5.1.3 CGAN Top-1=0.6 的实际意义（中等相似度，药效团相似但骨架多样）

### 5.2 局限性
- 5.2.1 训练集偏小（356 个化合物）
- 5.2.2 DMPS 体外条件与生理条件差异
- 5.2.3 Phase 模型未整合到端到端训练
- 5.2.4 CGAN 模式坍缩风险（bit 密度 0.028 vs 0.18）

### 5.3 未来工作
1. 多靶点泛化（Aβ、Tau、TDP-43）
2. 端到端多任务联合训练
3. 生成模型升级（Diffusion / Flow Matching）
4. 湿实验验证
5. 云端部署

---

## 6. Conclusion

- 三大创新总结：多模态蛋白表示 + 聚集动力学建模 + BBB 联合优化
- 核心指标回顾：AUROC 0.883, Phase Acc 97%, Dual-Sat 33.3%, Tanimoto 0.609
- 意义：首次将蛋白多模态表示、聚集相态预测与生成式 BBB 优化集成于统一端到端平台

---

## References（约 50 篇）

- 蛋白表示与深度学习：ESM-2, AlphaFold2, ProtBERT, MSA-Transformer
- 图神经网络：GAT, GATv2, GraphSAGE, SchNet
- 蛋白聚集动力学：Knowles 2009, Cohen 2012, Arosio 2015, Stevenson 2025
- 血脑屏障预测：B3DB (Meng 2021)
- 生成式分子设计：WGAN-GP, CGAN, JT-VAE, GraphDF
- 多任务学习：Focal Loss, Caruana 1997, Kendall 2018
- 评估指标：BEDROC, DeLong Test

---

## Supplementary Materials

- Fig. S1–S3: 完整模型架构图
- Table S1–S2: 超参数配置
- Fig. S4–S6: 训练曲线
- Table S2 / Fig. S7: 案例分析补充
- 复现性说明：代码仓库、数据预处理、Checkpoint 下载
- 伦理声明

---

## 论文结构总览

| 章节 | 字数（约） | 图表 |
|------|------------|------|
| Abstract | 250 | — |
| 1. Introduction | 2,000 | Fig. 1 |
| 2. Related Work | 5,000 | — |
| 3. Materials and Methods | 4,000 | Fig. 2–4, Table 1 |
| 4. Results | 3,000 | Fig. 5–8, Table 2–4 |
| 5. Discussion | 1,500 | — |
| 6. Conclusion | 300 | — |
| References | — | ~50 篇 |
| Supplementary | — | Fig. S1–S7, Table S1–S2 |
| **合计** | **~16,000 字** | **8 主图 + 4 主表 + 7 辅图** |
