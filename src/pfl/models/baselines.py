"""Non-learned baselines: constant predictors, nearest neighbour, template matching, inversion.

All map inputs are (N, 32, 32) differential maps (channel 0); scores use the validity mask
of `physics.measurement.valid_mask`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..physics.constants import SHAPES
from ..physics.forward import probe_transform, simulate_raw
from ..physics.measurement import gain_offset_fit, shift_maps, valid_mask

Tensor = torch.Tensor


def _flat_centered(x: Tensor, mask: Tensor) -> Tensor:
    """Masked, mean-removed, flattened maps: (..., H, W) -> (..., H*W)."""
    n = mask.sum()
    m = (x * mask).sum((-2, -1), keepdim=True) / n
    return ((x - m) * mask).flatten(-2)


def integer_shifts(x: Tensor, max_shift: int) -> tuple[Tensor, list[tuple[int, int]]]:
    """All integer translations within +-max_shift: (N, H, W) -> (N, S, H, W)."""
    offs = [(r, c) for r in range(-max_shift, max_shift + 1) for c in range(-max_shift, max_shift + 1)]
    out = torch.stack([shift_maps(x, torch.full((len(x),), float(r), device=x.device, dtype=x.dtype),
                                  torch.full((len(x),), float(c), device=x.device, dtype=x.dtype))
                       for r, c in offs], dim=1)
    return out, offs


# --------------------------------------------------------------------------- template scores
def ncc_scores(meas: Tensor, library: Tensor, max_shift: int = 2, chunk: int = 8192) -> tuple[Tensor, Tensor]:
    """Best normalised cross-correlation of each measured map with every library map.

    The measured maps are shifted (the library is not). Returns (scores (N, M), best shift index (N, M)).
    """
    mask = valid_mask(device=meas.device, dtype=meas.dtype)
    sh, _ = integer_shifts(meas, max_shift)
    a = _flat_centered(sh, mask)
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-30)  # (N, S, P)
    best = torch.empty((meas.shape[0], library.shape[0]), device=meas.device, dtype=meas.dtype)
    arg = torch.empty_like(best, dtype=torch.long)
    for s in range(0, library.shape[0], chunk):
        b = _flat_centered(library[s:s + chunk], mask)
        b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-30)  # (m, P)
        c = torch.einsum("nsp,mp->nsm", a, b)
        v, j = c.max(dim=1)
        best[:, s:s + chunk] = v
        arg[:, s:s + chunk] = j
    return best, arg


def fixed_gain_scores(meas: Tensor, library: Tensor, gain: Tensor, max_shift: int = 2,
                      chunk: int = 4096) -> Tensor:
    """Negative 1 - R^2 of meas ~ gain * library + offset (gain fixed per measured map).

    gain: (N,). Uses the amplitude information that NCC discards. Returns (N, M), higher is better.
    """
    mask = valid_mask(device=meas.device, dtype=meas.dtype)
    sh, _ = integer_shifts(meas, max_shift)
    a = _flat_centered(sh, mask)  # (N, S, P)
    aa = (a * a).sum(-1)  # (N, S)
    out = torch.empty((meas.shape[0], library.shape[0]), device=meas.device, dtype=meas.dtype)
    for s in range(0, library.shape[0], chunk):
        b = _flat_centered(library[s:s + chunk], mask)  # (m, P)
        ab = torch.einsum("nsp,mp->nsm", a, b)
        bb = (b * b).sum(-1)  # (m,)
        g = gain[:, None, None]
        sse = aa[..., None] - 2 * g * ab + g * g * bb[None, None, :]
        r = sse / aa[..., None].clamp_min(1e-30)
        out[:, s:s + chunk] = -r.min(dim=1).values
    return out


def library_probe_maps(raw_hz: np.ndarray, shape_idx: np.ndarray, device) -> Tensor:
    raw = torch.tensor(raw_hz, dtype=torch.float32, device=device)
    return probe_transform(raw, torch.tensor(shape_idx, device=device))


@dataclass
class TemplatePrediction:
    shape_idx: np.ndarray  # (N,)
    wld: np.ndarray  # (N, 3)
    class_scores: np.ndarray  # (N, 5) best score per class
    top_idx: np.ndarray  # (N, k) library indices of the k best templates


def predict_from_scores(scores: Tensor, lib_shape: np.ndarray, lib_wld: np.ndarray, k: int = 5) -> TemplatePrediction:
    s = scores.cpu().numpy()
    top = np.argsort(-s, axis=1)[:, :k]
    cls = np.stack([s[:, lib_shape == c].max(1) if (lib_shape == c).any() else np.full(len(s), -np.inf)
                    for c in range(len(SHAPES))], 1)
    return TemplatePrediction(shape_idx=lib_shape[top[:, 0]], wld=lib_wld[top[:, 0]], class_scores=cls, top_idx=top)


# --------------------------------------------------------------------------- simple baselines
def median_predictor(y_train: np.ndarray, n: int) -> np.ndarray:
    return np.tile(np.median(y_train, axis=0), (n, 1))


def nearest_neighbour(train_maps: Tensor, train_y_cls: np.ndarray, train_y_wld: np.ndarray,
                      test_maps: Tensor, metric: str = "l2"):
    """1-NN on raw maps (masked). metric: "l2" (raw distance) or "ncc" (shape only)."""
    mask = valid_mask(device=test_maps.device, dtype=test_maps.dtype)
    if metric == "l2":
        a = (test_maps * mask).flatten(-2)
        b = (train_maps * mask).flatten(-2)
        j = torch.cdist(a, b).argmin(1)
    else:
        a = _flat_centered(test_maps, mask)
        b = _flat_centered(train_maps, mask)
        a = a / a.norm(dim=-1, keepdim=True)
        b = b / b.norm(dim=-1, keepdim=True)
        j = (a @ b.T).argmax(1)
    j = j.cpu().numpy()
    return train_y_cls[j], train_y_wld[j]


# --------------------------------------------------------------------------- inversion
def invert_crack(meas: Tensor, freqs: list[float], shape: str, init_wld: np.ndarray,
                 shifts: Tensor, gains: Tensor | None = None, steps: int = 150, lr: float = 0.03,
                 bounds=((0.2, 2.0), (1.0, 24.0), (0.05, 3.8))) -> tuple[np.ndarray, float]:
    """Continuous fit of one (W, L, D) shared by all scans of a crack, for a fixed shape class.

    meas: (S, 32, 32) scans of one crack; freqs: their frequencies; shifts: (S, 2) pixel offsets
    (applied to the simulated maps). gains: (S,) fixed gains, or None for a closed-form free
    gain per scan (amplitude-invariant objective). Returns (wld, objective = mean 1 - R^2).
    """
    dev, dt = meas.device, meas.dtype
    lo = torch.tensor([b[0] for b in bounds], device=dev, dtype=dt)
    hi = torch.tensor([b[1] for b in bounds], device=dev, dtype=dt)
    x0 = torch.tensor(np.clip(init_wld, [b[0] + 1e-3 for b in bounds], [b[1] - 1e-3 for b in bounds]),
                      device=dev, dtype=dt)
    u = torch.logit((x0 - lo) / (hi - lo)).clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)
    mask = valid_mask(device=dev, dtype=dt)
    sidx = torch.tensor([SHAPES.index(shape)], device=dev)

    def objective(uu):
        wld = (lo + (hi - lo) * torch.sigmoid(uu))[None]
        rs = []
        for i, f in enumerate(freqs):
            sim = probe_transform(simulate_raw(shape, wld, freq=f), sidx)
            sim = shift_maps(sim, shifts[i:i + 1, 0], shifts[i:i + 1, 1])
            if gains is None:
                rs.append(gain_offset_fit(sim, meas[i:i + 1], mask)[2])
            else:
                n = mask.sum()
                g = gains[i]
                b = ((meas[i:i + 1] - g * sim) * mask).sum((-2, -1)) / n
                res = (meas[i:i + 1] - g * sim - b[:, None, None]) * mask
                mm = (meas[i:i + 1] * mask).sum((-2, -1)) / n
                tot = (((meas[i:i + 1] - mm[:, None, None]) * mask) ** 2).sum((-2, -1))
                rs.append((res ** 2).sum((-2, -1)) / tot)
        return torch.cat(rs).mean()

    best = (float("inf"), None)
    for _ in range(steps):
        opt.zero_grad()
        loss = objective(u)
        if loss.item() < best[0]:
            best = (loss.item(), (lo + (hi - lo) * torch.sigmoid(u)).detach().cpu().numpy().copy())
        loss.backward()
        opt.step()
    with torch.no_grad():
        final = objective(u).item()
    if final < best[0]:
        best = (final, (lo + (hi - lo) * torch.sigmoid(u)).detach().cpu().numpy().copy())
    return best[1], best[0]
