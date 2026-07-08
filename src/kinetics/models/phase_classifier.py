import torch
import torch.nn as nn

class PhaseClassifier(nn.Module):
    """
    蛋白质聚集相分类器 - 多任务学习模型
    
    架构特点：
    - 主干网络：2层全连接 + LayerNorm + Dropout，提取高层特征
    - 残差连接：原始4维特征直接投影到隐藏层，保留底层信息
    - 双输出头：分类头预测3个阶段，回归头预测2个相变时间点
    
    α-Synuclein 浓度归一化值 抑制剂浓度归一化值 药蛋白比/浓度比值归一化值 时间归一化值
    输入：4维特征 [asyn_norm, dmps_norm, ratio_norm, t_norm]
    输出：(logits, t_pred) - 分类logits(3类) 和 归一化时间点(2个)
    """
    def __init__(self, hidden=128, dropout=0.3):
        super().__init__()
        # 主干特征提取网络：4 -> 128 -> 128 -> 64
        self.backbone = nn.Sequential(
            nn.Linear(4, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU()
        )
        # 残差投影：将原始4维特征映射到64维，与主干输出相加
        self.res_proj = nn.Linear(4, hidden // 2)
        # 分类头：64 -> 32 -> 3（lag/growth/plateau）
        self.cls_head = nn.Sequential(
            nn.Linear(hidden // 2, 32), nn.ReLU(),
            nn.Linear(32, 3)
        )
        # 回归头：64 -> 32 -> 2（t_lag, t_plateau），Sigmoid输出归一化到[0,1]
        self.reg_head = nn.Sequential(
            nn.Linear(hidden // 2, 32), nn.ReLU(),
            nn.Linear(32, 2), nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.backbone(x) + self.res_proj(x)
        logits = self.cls_head(feat)
        t_pred = self.reg_head(feat)
        return logits, t_pred


class PhaseLoss(nn.Module):
    def __init__(self, class_weights=None, lam=0.3):
        super().__init__()
        w = class_weights if class_weights is not None else torch.tensor([1.0, 2.5, 1.0])
        self.ce = nn.CrossEntropyLoss(weight=w)
        self.lam = lam

    def forward(self, logits, t_pred, phase_labels, t_targets, phase_mask_growth):
        l_ce = self.ce(logits, phase_labels)
        if phase_mask_growth.sum() > 0:
            l_reg = nn.functional.mse_loss(
                t_pred[phase_mask_growth], t_targets[phase_mask_growth])
        else:
            l_reg = torch.tensor(0.0)
        return l_ce + self.lam * l_reg
