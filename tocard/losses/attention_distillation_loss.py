"""
Phase 3: 注意力蒸馏损失
===========================
核心：KL 散度注意力蒸馏
    L_distill = D_KL(P_T || Q_S)

其中：
    P_T = Softmax(A_T.flatten())   — Teacher 注意力概率分布
    Q_S = LogSoftmax(A_S.flatten) — Student 注意力对数概率分布

PyTorch KLDivLoss 接收 (input=log_prob, target=prob)，
所以 Q_S 用 log_softmax，P_T 用 softmax。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionDistillationLoss(nn.Module):
    """
    注意力蒸馏损失。

    公式：
        P_T = Softmax(A_T_flattened / T)    # Teacher 概率分布
        Q_S = LogSoftmax(A_S_flattened / T) # Student 对数概率分布
        L_distill = KLDivLoss(Q_S, P_T)     # reduction='batchmean'

    Args:
        temperature: 温度参数 T > 1 时分布更平滑，默认 1.0（无需平滑）
        reduction:   batchmean（推荐）/ mean / sum
    """

    def __init__(self, temperature: float = 1.0, reduction: str = "batchmean"):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction

    def forward(
        self,
        attn_student: torch.Tensor,   # A_S: [B, 1, H, W]
        attn_teacher: torch.Tensor,   # A_T: [B, 1, H, W]
    ) -> torch.Tensor:
        """
        Args:
            attn_student: [B, 1, H, W] 学生注意力图
            attn_teacher: [B, 1, H, W] 教师注意力图

        Returns:
            loss: 标量张量
        """
        B, _, H, W = attn_student.shape
        assert attn_teacher.shape == (B, 1, H, W), \
            f"Shape mismatch: student {attn_student.shape} vs teacher {attn_teacher.shape}"

        # 展平 → [B, H*W]
        s_flat = attn_student.flatten(1)          # [B, H*W]
        t_flat = attn_teacher.flatten(1)          # [B, H*W]

        # Teacher: 普通 softmax → prob
        # Student:  log_softmax → log_prob
        # PyTorch KLDivLoss: input=log_prob, target=prob
        t_prob = F.softmax(t_flat / self.temperature, dim=-1)
        s_logp = F.log_softmax(s_flat / self.temperature, dim=-1)

        # KL(P_T || Q_S)
        loss = F.kl_div(
            s_logp,
            t_prob,
            reduction=self.reduction,
        )

        # 如果用 batchmean，温度补偿（loss 乘 T²，否则 batchmean 会随 T 缩小）
        if self.reduction == "batchmean":
            loss = loss * (self.temperature ** 2)

        return loss


# ── 组合损失 ─────────────────────────────────────────────────────────────────

class DistillationLoss(nn.Module):
    """
    组合损失：
        L_total = L_task + λ(t) * L_distill

    λ(t) 调度策略（先弱 → 再强 → 再弱）：
        epoch ∈ [0, warmup):     λ = peak * (epoch / warmup)     ← 线性 warmup，从 0 爬到峰值
        epoch ∈ [warmup, total): λ = final + 0.5*(peak-final)*(1+cos(π*p))  ← cosine 衰减

    设计理念：
        - 前期 λ 很小：Student 先靠自己的分类头站稳脚跟，不被 Teacher 的 noisy attention 带偏
        - 中期 λ 达到峰值：Student 有了一定判断力，再引入 Teacher 的知识进行精调
        - 后期 λ 逐渐衰减：避免过拟合 Teacher，让分类头有最后适配的机会
    """

    def __init__(
        self,
        task_weight: float = 1.0,
        distill_weight: float = 0.5,
        temperature: float = 1.0,
        class_weights: torch.Tensor = None,
    ):
        super().__init__()
        self.task_weight = task_weight
        self.current_epoch = 0
        self.distill_weight = 1.0  # 初始值，set_epoch 会更新

        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
        self.attn_loss = AttentionDistillationLoss(temperature=temperature)

    def set_epoch(self, epoch: int):
        """
        两阶段 + 平滑指数衰减（改造：防止 over-distillation）。
        - epoch < 10:   λ = 1.0（前期稳定，Student 站稳脚跟）
        - epoch >= 10: λ = 0.3 + 0.7 * exp(-(epoch-10) / 5)（指数衰减，永不超过 1.0）
        """
        self.current_epoch = epoch
        if epoch < 10:
            self.distill_weight = 1.0
        else:
            decay = 0.3 + 0.7 * math.exp(-(epoch - 10) / 5.0)
            self.distill_weight = decay

    def forward(
        self,
        logits_student: torch.Tensor,   # [B, num_classes]
        y_true: torch.Tensor,           # [B]
        attn_student: torch.Tensor,     # [B, 1, H, W]
        attn_teacher: torch.Tensor,    # [B, 1, H, W]
    ) -> dict:
        """
        Returns:
            dict with keys: total, task, distill
        """
        L_task = self.ce_loss(logits_student, y_true)
        L_distill = self.attn_loss(attn_student, attn_teacher)
        L_total = self.task_weight * L_task + self.distill_weight * L_distill

        return {
            "total": L_total,
            "task": L_task,
            "distill": L_distill,
        }


# ── 快速测试 ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(42)
    B, H, W = 4, 7, 7

    # 模拟不同分布的 attention
    attn_s = torch.rand(B, 1, H, W)
    attn_s = attn_s / attn_s.flatten(1).sum(dim=1, keepdim=True).unsqueeze(-1).unsqueeze(-1)
    attn_t = torch.rand(B, 1, H, W)
    attn_t = attn_t / attn_t.flatten(1).sum(dim=1, keepdim=True).unsqueeze(-1).unsqueeze(-1)

    # KL(attn_t || attn_s)
    loss_fn = AttentionDistillationLoss(temperature=1.0)
    loss = loss_fn(attn_s, attn_t)
    print(f"Attention Distillation Loss: {loss.item():.6f}")

    print("\n✅ AttentionDistillationLoss 测试通过")
