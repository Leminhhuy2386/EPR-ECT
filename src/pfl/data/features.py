"""Model inputs: one pipeline for simulated and measured maps.

Channel 0 is the differential map, channel 1 its gradient magnitude.

Modes
- "legacy": reproduces the old code. Simulated maps: probe transform, unsmoothed gradient.
  Real maps: border-median nulling and a gradient taken on a Gaussian-smoothed (sigma 0.6) copy
  (`shared/load_real_experiment_data.py:137-188`). Sim and real are processed differently.
- "parity": the same operations on both domains: optional border nulling, then an optional
  Gaussian smoothing before the gradient, with identical settings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..physics.forward import gradient_magnitude, probe_transform

Tensor = torch.Tensor


@dataclass(frozen=True)
class FeatureConfig:
    mode: str = "parity"  # "parity" | "legacy"
    border_null: bool = True
    smooth_sigma: float = 0.0  # Gaussian sigma (pixels) before the gradient; 0 = none

    def __post_init__(self) -> None:
        if self.mode not in ("parity", "legacy"):
            raise ValueError(f"unknown feature mode {self.mode!r}")


def border_median(x: Tensor, width: int = 3) -> Tensor:
    """Median of the 3-pixel border, as legacy (corner pixels counted twice). (..., H, W) -> (...)."""
    parts = [x[..., :width, :], x[..., -width:, :], x[..., :, :width].transpose(-1, -2),
             x[..., :, -width:].transpose(-1, -2)]
    flat = torch.cat([p.reshape(*x.shape[:-2], -1) for p in parts], dim=-1)
    # numpy median averages the two middle values for an even count; torch.median does not.
    s, _ = torch.sort(flat, dim=-1)
    n = s.shape[-1]
    return s[..., n // 2] if n % 2 else 0.5 * (s[..., n // 2 - 1] + s[..., n // 2])


def gaussian_blur(x: Tensor, sigma: float) -> Tensor:
    """Separable Gaussian blur of (..., H, W) maps, equal to scipy.ndimage.gaussian_filter
    (mode "reflect" = symmetric padding, truncate 4.0). Differentiable, runs on any device."""
    if sigma <= 0:
        return x
    r = int(4.0 * sigma + 0.5)
    k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (k / sigma) ** 2)
    k = k / k.sum()
    shp = x.shape
    y = x.reshape(-1, 1, shp[-2], shp[-1])
    for dim in (-2, -1):
        lo = torch.flip(y.narrow(dim, 0, r), dims=(dim,))
        hi = torch.flip(y.narrow(dim, y.shape[dim] - r, r), dims=(dim,))
        y = torch.cat([lo, y, hi], dim=dim)
        w = k.view(1, 1, -1, 1) if dim == -2 else k.view(1, 1, 1, -1)
        y = torch.nn.functional.conv2d(y, w)
    return y.reshape(shp)


def two_channel(ch0: Tensor, cfg: FeatureConfig, domain: str) -> Tensor:
    """(N, 32, 32) differential maps -> (N, 2, 32, 32) model input (unscaled)."""
    if cfg.mode == "legacy":
        if domain == "sim":
            x0 = ch0
            g = gradient_magnitude(x0)
        else:
            x0 = ch0 - border_median(ch0)[..., None, None]
            g = gradient_magnitude(gaussian_blur(x0, 0.6))
    else:
        x0 = ch0 - border_median(ch0)[..., None, None] if cfg.border_null else ch0
        g = gradient_magnitude(gaussian_blur(x0, cfg.smooth_sigma))
    return torch.stack([x0, g], dim=1)


def sim_inputs(raw_hz: Tensor, shape_idx: Tensor, cfg: FeatureConfig) -> Tensor:
    return two_channel(probe_transform(raw_hz, shape_idx), cfg, "sim")


def real_inputs(maps: Tensor, cfg: FeatureConfig) -> Tensor:
    """Measured files are already differential maps in the model orientation."""
    return two_channel(maps, cfg, "real")


# --------------------------------------------------------------------------- scalers
@dataclass
class ChannelScaler:
    """Per-channel standardisation fitted on training inputs only."""

    mean: np.ndarray | None = None
    std: np.ndarray | None = None

    def fit(self, x: Tensor) -> "ChannelScaler":
        x64 = x.double()
        self.mean = x64.mean(dim=(0, 2, 3)).cpu().numpy()
        self.std = x64.std(dim=(0, 2, 3), unbiased=False).cpu().numpy()
        return self

    def transform(self, x: Tensor) -> Tensor:
        m = torch.as_tensor(self.mean, dtype=x.dtype, device=x.device)[None, :, None, None]
        s = torch.as_tensor(self.std, dtype=x.dtype, device=x.device)[None, :, None, None]
        return (x - m) / s

    def inverse_channel0(self, x0: Tensor) -> Tensor:
        return x0 * float(self.std[0]) + float(self.mean[0])

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, s: dict) -> "ChannelScaler":
        return cls(np.asarray(s["mean"]), np.asarray(s["std"]))


@dataclass
class TargetScaler:
    """Maps W, L, D (mm) to [0, 1] via (y - lo) / (hi - lo).

    The legacy scaling y / max_train is the special case lo = 0, hi = max_train.
    A range wider than the training grid lets a sigmoid head predict outside it.
    """

    lo: np.ndarray
    hi: np.ndarray

    @classmethod
    def legacy(cls, y_train: np.ndarray) -> "TargetScaler":
        return cls(np.zeros(3), y_train.max(axis=0).astype(np.float64))

    @classmethod
    def physical(cls, lo=(0.1, 1.0, 0.05), hi=(2.5, 25.0, 4.0)) -> "TargetScaler":
        return cls(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))

    def transform(self, y):
        if isinstance(y, torch.Tensor):
            lo = torch.as_tensor(self.lo, dtype=y.dtype, device=y.device)
            hi = torch.as_tensor(self.hi, dtype=y.dtype, device=y.device)
            return (y - lo) / (hi - lo)
        return (y - self.lo) / (self.hi - self.lo)

    def inverse(self, y):
        if isinstance(y, torch.Tensor):
            lo = torch.as_tensor(self.lo, dtype=y.dtype, device=y.device)
            hi = torch.as_tensor(self.hi, dtype=y.dtype, device=y.device)
            return y * (hi - lo) + lo
        return y * (self.hi - self.lo) + self.lo

    def state(self) -> dict:
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist()}

    @classmethod
    def from_state(cls, s: dict) -> "TargetScaler":
        return cls(np.asarray(s["lo"]), np.asarray(s["hi"]))
