"""Physics-consistency losses between an input map and the forward model at predicted parameters.

legacy_physics_loss   (arm A1, replica of the old code): true class, log1p(SSE / ||x||^2),
                      applied to labelled training inputs.
expected_residual_loss (arm A2 / TTA): sum_k p_k * r_k with r_k the normalised residual of
                      class k at its own predicted sizes; meant for UNLABELLED inputs. Adds a
                      KL(mean p || uniform) term so the class distribution cannot collapse.

Errors are raised, never silently turned into a zero loss.
"""

from __future__ import annotations

import math

import torch

from ..physics.measurement import valid_mask

Tensor = torch.Tensor


def legacy_physics_loss(x0: Tensor, sim: Tensor) -> Tensor:
    """x0, sim: (B, 32, 32) measured (de-standardised) and simulated differential maps."""
    sse = ((x0 - sim) ** 2).sum((-2, -1))
    return torch.log1p(sse / (x0 ** 2).sum((-2, -1)).clamp_min(1e-30)).mean()


def normalised_residual(x0: Tensor, sim: Tensor, gain_mode: str = "fixed", gain: Tensor | None = None,
                        use_mask: bool = True) -> Tensor:
    """1 - R^2 style residual of x0 ~ g * sim + b per sample. Shapes (..., 32, 32) -> (...).

    gain_mode: "fixed" (g = gain or 1, b fitted), "closed_form" (g and b fitted per sample).
    """
    mask = (valid_mask(device=x0.device, dtype=x0.dtype) if use_mask
            else torch.ones(x0.shape[-2:], device=x0.device, dtype=x0.dtype))
    n = mask.sum()
    mx = (x0 * mask).sum((-2, -1), keepdim=True) / n
    ms = (sim * mask).sum((-2, -1), keepdim=True) / n
    a = (x0 - mx) * mask
    s = (sim - ms) * mask
    if gain_mode == "closed_form":
        g = (a * s).sum((-2, -1), keepdim=True) / (s * s).sum((-2, -1), keepdim=True).clamp_min(1e-30)
    elif gain_mode == "fixed":
        g = 1.0 if gain is None else gain
    else:
        raise ValueError(gain_mode)
    return ((a - g * s) ** 2).sum((-2, -1)) / (a * a).sum((-2, -1)).clamp_min(1e-30)


def expected_residual_loss(x0: Tensor, logits: Tensor, sims: Tensor, gain_mode: str = "fixed",
                           gain: Tensor | None = None, prior_kl: float = 0.1) -> tuple[Tensor, dict]:
    """x0: (B, 32, 32); logits: (B, C); sims: (B, C, 32, 32) simulated map of every class at its
    predicted sizes. Returns the loss and diagnostics."""
    p = torch.softmax(logits, dim=1)
    r = normalised_residual(x0[:, None], sims, gain_mode, gain)  # (B, C)
    loss = (p * r).sum(1).mean()
    pm = p.mean(0)
    kl = (pm * (torch.log(pm.clamp_min(1e-12)) + math.log(p.shape[1]))).sum()
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite physics loss")
    return loss + prior_kl * kl, {"phys_resid": loss.detach(), "phys_kl": kl.detach(),
                                  "resid_argmin": r.argmin(1).detach()}
