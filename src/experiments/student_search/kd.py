"""Knowledge-distillation objective with capacity-conditioned alpha."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .search_space import adaptive_alpha


def capacity_alpha(params: int, min_params: int, max_params: int) -> float:
    return adaptive_alpha(params, min_params, max_params)


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float,
    temperature: float,
    t2_scale: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """alpha * CE + (1-alpha) * [T^2] * KL(teacher || student).

    The base paper's Eq. (5) does not show the T^2 multiplier. Set t2_scale=False
    to reproduce that loss exactly; t2_scale=True is the standard Hinton form.
    """
    student_logits = student_logits.float()
    teacher_logits = teacher_logits.float()
    ce = F.cross_entropy(student_logits, labels, label_smoothing=0.1)
    kl = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    )
    weight = temperature**2 if t2_scale else 1.0
    total = alpha * ce + (1.0 - alpha) * weight * kl
    return total, ce.detach(), kl.detach()
