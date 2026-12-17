"""Supervised multitask loss: cross-entropy + per-target MSE, Kendall or fixed weighting."""

from __future__ import annotations

import torch
import torch.nn.functional as F

Tensor = torch.Tensor


def multitask_loss(logits: Tensor, wld_norm: Tensor, y_cls: Tensor, y_norm: Tensor, log_var: Tensor,
                   weighting: str = "kendall") -> tuple[Tensor, dict]:
    """wld_norm: (B, 3) predictions for the true class, y_norm: (B, 3) targets in [0, 1].

    kendall: sum_i exp(-s_i) L_i + s_i / 2 (legacy `compute_combined_loss`);
    fixed:   L_clf + mean(L_W, L_L, L_D).
    """
    l_clf = F.cross_entropy(logits, y_cls)
    l_reg = ((wld_norm - y_norm) ** 2).mean(0)  # (3,)
    parts = torch.cat([l_clf[None], l_reg])
    if weighting == "kendall":
        total = (torch.exp(-log_var) * parts + 0.5 * log_var).sum()
    elif weighting == "fixed":
        total = l_clf + l_reg.mean()
    else:
        raise ValueError(weighting)
    return total, {"clf": l_clf.detach(), "reg": l_reg.mean().detach()}


def selection_score(logits: Tensor, wld_norm: Tensor, y_cls: Tensor, y_norm: Tensor) -> Tensor:
    """Fixed, weighting-independent validation criterion: CE + mean normalised MSE."""
    return F.cross_entropy(logits, y_cls) + ((wld_norm - y_norm) ** 2).mean()
