"""
Attention distillation losses for teacher-student training.

The core loss aligns flattened teacher and student attention distributions using
KL divergence, with an optional schedule for the distillation weight.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionDistillationLoss(nn.Module):
    """
    # Implementation note.

    # Implementation note.
        P_T = Softmax(A_T_flattened / T)    # Teacher
        Q_S = LogSoftmax(A_S_flattened / T) # Student
        L_distill = KLDivLoss(Q_S, P_T)     # reduction='batchmean'

    Args:
        # Implementation note.
        # Implementation note.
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
            attn_student: [B, 1, H, W] info 
            attn_teacher: [B, 1, H, W] info 

        Returns:
            # Implementation note.
        """
        B, _, H, W = attn_student.shape
        assert attn_teacher.shape == (B, 1, H, W), \
            f"Shape mismatch: student {attn_student.shape} vs teacher {attn_teacher.shape}"

        # Implementation note.
        s_flat = attn_student.flatten(1)          # [B, H*W]
        t_flat = attn_teacher.flatten(1)          # [B, H*W]

        # Model setup.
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

        # Loss configuration.
        if self.reduction == "batchmean":
            loss = loss * (self.temperature ** 2)

        return loss


# Implementation note.

class DistillationLoss(nn.Module):
    """
    # Implementation note.
        L_total = L_task + λ(t) * L_distill

    λ(t) (info → info → info): 
        epoch ∈ [0, warmup):     λ = peak * (epoch / warmup)     ← info  warmup, info  0 info 
        epoch ∈ [warmup, total): λ = final + 0.5*(peak-final)*(1+cos(π*p))  ← cosine Info: 
        # Implementation note.
        # Implementation note.
        # Implementation note.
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
        self.distill_weight = 1.0  # Info, set_epoch info 

        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
        self.attn_loss = AttentionDistillationLoss(temperature=temperature)

    def set_epoch(self, epoch: int):
        """
        # Implementation note.
        - epoch < 10:   λ = 1.0(Info, Student)
        - epoch >= 10: λ = 0.3 + 0.7 * exp(-(epoch-10) / 5)(info  1.0)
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


# Implementation note.

if __name__ == "__main__":
    torch.manual_seed(42)
    B, H, W = 4, 7, 7

    # Attention-flow handling.
    attn_s = torch.rand(B, 1, H, W)
    attn_s = attn_s / attn_s.flatten(1).sum(dim=1, keepdim=True).unsqueeze(-1).unsqueeze(-1)
    attn_t = torch.rand(B, 1, H, W)
    attn_t = attn_t / attn_t.flatten(1).sum(dim=1, keepdim=True).unsqueeze(-1).unsqueeze(-1)

    # KL(attn_t || attn_s)
    loss_fn = AttentionDistillationLoss(temperature=1.0)
    loss = loss_fn(attn_s, attn_t)
    print(f"Attention Distillation Loss: {loss.item():.6f}")

    print("\n✅ AttentionDistillationLoss info ")
