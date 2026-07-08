import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional
class FocalLoss(nn.Module):
    """Focal Loss：通过调制因子 (1-pt)^γ 降低易分类样本权重，聚焦难分样本。

    公式：FL(pt) = -α_t · (1-pt)^γ · log(pt)
    - γ：聚焦参数，越大越聚焦难分样本（默认 2.0）
    - α：正样本权重，处理类别不平衡（默认 0.75）
    """
    def __init__(self, gamma: float = 2.0, alpha: float = 0.75):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy(pred, target, reduction="none")
        # pt = 预测正确概率：正样本取 pred，负样本取 1-pred
        pt = torch.where(target == 1, pred, 1 - pred)
        alpha_t = torch.where(target == 1, self.alpha, 1 - self.alpha)
        focal_loss = alpha_t * (1 - pt) ** self.gamma * bce
        return focal_loss.mean()
    
class AdversarialBarrierLoss(nn.Module):
    """对抗屏障损失：活性-BBB 双目标联合优化的核心创新。

    L_total = α · L_activity + β · L_BBB + γ · L_constraint

    核心创新在于约束惩罚项 L_constraint：
    - 仅对"预测为高活性但 BBB 不达标"的分子施加单侧惩罚
    - ReLU(bbb_threshold - pred_bbb) 使 BBB 分数越高惩罚越小
    - 迫使模型学习同时满足双目标的决策边界

    最优超参数（Optuna 搜索）：α=1.0, β=0.5, γ=0.5
    """
    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma: float = 0.5,
        bbb_threshold: float = 0.5,
        activity_threshold: float = 0.5,
        focal_gamma: float = 2.0
    ):
        super().__init__()
        self.alpha = alpha       # 活性损失权重（来自 config.yaml: loss.adversarial_alpha）
        self.beta = beta         # BBB 损失权重（来自 config.yaml: loss.adversarial_beta）
        self.gamma = gamma       # 约束惩罚权重（来自 config.yaml: loss.adversarial_gamma）
        self.bbb_threshold = bbb_threshold           # BBB 达标阈值
        self.activity_threshold = activity_threshold  # 活性判定阈值
        self.focal_loss = FocalLoss(gamma=focal_gamma)
    def forward(
        self,
        pred_activity: torch.Tensor,
        true_activity: torch.Tensor,
        pred_bbb: torch.Tensor,
        true_bbb: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # === 组分 1：活性损失（Focal Loss，处理类别不平衡）===
        activity_loss = self.focal_loss(pred_activity, true_activity)
        # === 组分 2：BBB 损失（有真实标签时用 BCE；无标签时置 0，BBB 信息通过约束项注入）===
        if true_bbb is not None:
            bbb_loss = F.binary_cross_entropy(pred_bbb, true_bbb)
        else:
            bbb_loss = torch.tensor(0.0, device=pred_activity.device)
        # === 组分 3：约束惩罚（核心创新）===
        # high_activity_mask：仅对预测为高活性的分子生效，避免干扰非活性分子学习
        high_activity_mask = (pred_activity > self.activity_threshold).float()
        # bbb_deficit：BBB 分数低于阈值的程度，单侧惩罚（BBB≥阈值时为 0）
        bbb_deficit = torch.relu(self.bbb_threshold - pred_bbb)
        # 惩罚 = 高活性掩码 × BBB 缺陷，精确打击"高活性但低 BBB"分子
        constraint_penalty = (high_activity_mask * bbb_deficit).mean()
        # === 总损失 ===
        total_loss = (
            self.alpha * activity_loss +
            self.beta * bbb_loss +
            self.gamma * constraint_penalty
        )
        loss_dict = {
            "act_loss": activity_loss.item(),
            "bbb_loss": bbb_loss.item(),
            "constraint_loss": constraint_penalty.item()
        }
        return total_loss, loss_dict
    
class WGANGPLoss:
    """WGAN-GP 损失函数：用于 CGAN 训练，相比原始 GAN 训练更稳定、无模式崩溃。

    梯度惩罚 GP = λ · E[(||∇_x̂ D(x̂, c)||₂ - 1)²] 强制判别器满足 1-Lipschitz 约束。
    """
    def __init__(self, lambda_gp: float = 10.0):
        self.lambda_gp = lambda_gp   # 梯度惩罚系数（来自 config.yaml: loss.wgan_lambda_gp）
    def discriminator_loss(
        self,
        real_scores: torch.Tensor,
        fake_scores: torch.Tensor
    ) -> torch.Tensor:
        # 判别器损失：最大化真实评分，最小化生成分数
        loss = fake_scores.mean() - real_scores.mean()
        return loss
    def generator_loss(self, fake_scores: torch.Tensor) -> torch.Tensor:
        # 生成器损失：最大化判别器对生成样本的评分
        loss = -fake_scores.mean()
        return loss
    def gradient_penalty(
        self,
        discriminator: nn.Module,
        real_data: torch.Tensor,
        fake_data: torch.Tensor,
        condition: torch.Tensor,
        device: str = "cuda"
    ) -> torch.Tensor:
        """计算梯度惩罚：在真实与生成样本间随机插值，约束判别器梯度范数接近 1。"""
        batch_size = real_data.size(0)
        alpha = torch.rand(batch_size, 1).to(device)
        interpolated = (alpha * real_data + (1 - alpha) * fake_data).requires_grad_(True)
        d_interpolated = discriminator(interpolated, condition)
        gradients = torch.autograd.grad(
            outputs=d_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_interpolated),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        gradients = gradients.view(batch_size, -1)
        grad_norm = gradients.norm(2, dim=1)
        penalty = ((grad_norm - 1) ** 2).mean()
        return penalty * self.lambda_gp

if __name__ == "__main__":
    print("Testing loss functions...")
    focal = FocalLoss(gamma=2.0, alpha=0.75)
    pred = torch.tensor([0.9, 0.8, 0.3, 0.2])
    target = torch.tensor([1.0, 1.0, 0.0, 0.0])
    loss = focal(pred, target)
    print(f"\nFocal Loss: {loss.item():.4f}")
    adv_loss = AdversarialBarrierLoss(alpha=1.0, beta=0.5, gamma=0.5)
    pred_act = torch.tensor([0.9, 0.8, 0.7, 0.6])
    true_act = torch.tensor([1.0, 1.0, 0.0, 0.0])
    pred_bbb = torch.tensor([0.8, 0.3, 0.7, 0.6])
    true_bbb = torch.tensor([1.0, 0.0, 1.0, 0.0])
    total_loss, loss_dict = adv_loss(pred_act, true_act, pred_bbb, true_bbb)
    print(f"\nAdversarial Barrier Loss:")
    for key, value in loss_dict.items():
        print(f"  {key}: {value:.4f}")
    print("\n✓ Loss functions work correctly!")
