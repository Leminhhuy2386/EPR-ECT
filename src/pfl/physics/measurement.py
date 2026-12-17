"""Measurement model linking a simulated probe map to a measured one: gain, offset, shift.

measured ~= gain * shift(simulated, sx, sy) + offset, evaluated on a validity mask that
drops the padded rows/columns of the real files (row 0 duplicates row 1, the last two
columns duplicate the third-last).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

Tensor = torch.Tensor


def valid_mask(h: int = 32, w: int = 32, device=None, dtype=torch.float32) -> Tensor:
    m = torch.ones((h, w), device=device, dtype=dtype)
    m[0, :] = 0
    m[:, -2:] = 0
    return m


def shift_maps(x: Tensor, sx: Tensor, sy: Tensor) -> Tensor:
    """Sub-pixel translation of (B, H, W) maps by (sx, sy) pixels (rows, cols); edge padding."""
    b, h, w = x.shape
    ys = torch.arange(h, device=x.device, dtype=x.dtype)
    xs = torch.arange(w, device=x.device, dtype=x.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    src_r = gy[None] - sx[:, None, None]
    src_c = gx[None] - sy[:, None, None]
    grid = torch.stack([2 * src_c / (w - 1) - 1, 2 * src_r / (h - 1) - 1], dim=-1)
    return F.grid_sample(x[:, None], grid, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]


def gain_offset_fit(sim: Tensor, meas: Tensor, mask: Tensor, fit_offset: bool = True):
    """Closed-form least squares meas ~ g * sim + b on the mask. Shapes (..., H, W).

    Returns gain, offset, residual energy ratio r = SSE / sum((meas - mean)^2) (= 1 - R^2).
    """
    n = mask.sum()
    if fit_offset:
        ms = (sim * mask).sum((-2, -1)) / n
        mm = (meas * mask).sum((-2, -1)) / n
        s0 = (sim - ms[..., None, None]) * mask
        m0 = (meas - mm[..., None, None]) * mask
        g = (s0 * m0).sum((-2, -1)) / (s0 * s0).sum((-2, -1)).clamp_min(1e-30)
        b = mm - g * ms
    else:
        g = (sim * meas * mask).sum((-2, -1)) / (sim * sim * mask).sum((-2, -1)).clamp_min(1e-30)
        b = torch.zeros_like(g)
    resid = (meas - g[..., None, None] * sim - b[..., None, None]) * mask
    mm = (meas * mask).sum((-2, -1)) / n
    tot = (((meas - mm[..., None, None]) * mask) ** 2).sum((-2, -1)).clamp_min(1e-30)
    return g, b, (resid ** 2).sum((-2, -1)) / tot


@dataclass
class AlignmentFit:
    gain: Tensor
    offset: Tensor
    sx: Tensor
    sy: Tensor
    resid: Tensor  # 1 - R^2


def fit_alignment(sim: Tensor, meas: Tensor, max_shift: float = 3.0, step: float = 0.25,
                  mask: Tensor | None = None, fixed_gain: Tensor | None = None) -> AlignmentFit:
    """Grid search over sub-pixel shifts, closed-form gain/offset at each shift.

    sim, meas: (B, H, W). If `fixed_gain` (B,) is given, only the offset is fitted.
    """
    if mask is None:
        mask = valid_mask(*meas.shape[-2:], device=meas.device, dtype=meas.dtype)
    offs = torch.arange(-max_shift, max_shift + 1e-9, step, device=sim.device, dtype=sim.dtype)
    best = None
    for sx in offs:
        sh = torch.stack([shift_maps(sim, sx.expand(sim.shape[0]), sy.expand(sim.shape[0])) for sy in offs], 1)
        if fixed_gain is None:
            g, b, r = gain_offset_fit(sh, meas[:, None], mask)
        else:
            g = fixed_gain[:, None].expand(-1, len(offs))
            n = mask.sum()
            b = ((meas[:, None] - g[..., None, None] * sh) * mask).sum((-2, -1)) / n
            resid = (meas[:, None] - g[..., None, None] * sh - b[..., None, None]) * mask
            mm = (meas * mask).sum((-2, -1)) / n
            tot = (((meas - mm[:, None, None]) * mask) ** 2).sum((-2, -1)).clamp_min(1e-30)
            r = (resid ** 2).sum((-2, -1)) / tot[:, None]
        j = r.argmin(dim=1)
        cand = (r.gather(1, j[:, None])[:, 0], g.gather(1, j[:, None])[:, 0], b.gather(1, j[:, None])[:, 0],
                sx.expand(sim.shape[0]), offs[j])
        if best is None:
            best = list(cand)
        else:
            better = cand[0] < best[0]
            best = [torch.where(better, c, o) for c, o in zip(cand, best)]
    r, g, b, sxb, syb = best
    return AlignmentFit(gain=g, offset=b, sx=sxb, sy=syb, resid=r)
