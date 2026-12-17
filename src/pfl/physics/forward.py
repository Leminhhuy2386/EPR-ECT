"""Forward model: crack (shape, W, L, D) -> raw Hz map -> differential probe map."""

from __future__ import annotations

import torch

from .constants import DEFAULT_PROBE, SHAPES, ProbeConstants, skin_depth_mm
from .kernels import SIGMA_BY_SHAPE

Tensor = torch.Tensor
STEP_IDX = (SHAPES.index("Step_R"), SHAPES.index("Step_T"))


def scan_grid(probe: ProbeConstants = DEFAULT_PROBE, *, device=None, dtype=torch.float32):
    """Evaluation grid of the legacy model (X along rows = width, Y along columns = length)."""
    xs = torch.linspace(-probe.extent, probe.extent, probe.n_points, device=device, dtype=dtype)
    return torch.meshgrid(xs, xs, indexing="ij")


def simulate_raw(
    shape: str,
    wld: Tensor,
    *,
    freq: float | None = None,
    lift_off: float | None = None,
    probe: ProbeConstants = DEFAULT_PROBE,
    chunk: int = 32,
) -> Tensor:
    """Raw simulated Hz map for one shape class.

    wld: (B, 3) tensor of W, L, D in mm (its dtype/device are used; gradients flow through).
    Returns (B, 32, 32) in the legacy amplitude units.
    """
    if wld.ndim != 2 or wld.shape[1] != 3:
        raise ValueError(f"wld must be (B, 3), got {tuple(wld.shape)}")
    fn = SIGMA_BY_SHAPE[shape]
    delta = skin_depth_mm(probe.freq if freq is None else freq, probe.sigma, probe.mu)
    z = probe.lift_off if lift_off is None else lift_off
    X, Y = scan_grid(probe, device=wld.device, dtype=wld.dtype)
    outs = []
    for s in range(0, wld.shape[0], chunk):
        p = wld[s:s + chunk]
        outs.append(fn(p[:, 0], p[:, 1], p[:, 2], delta, z, X, Y))
    return probe.amplitude * torch.cat(outs, dim=0)


def simulate_raw_mixed(shape_idx: Tensor, wld: Tensor, **kw) -> Tensor:
    """Raw maps for a batch with mixed shape classes (grouped per class internally)."""
    out = wld.new_empty((wld.shape[0], 32, 32))
    for k, name in enumerate(SHAPES):
        sel = (shape_idx == k).nonzero(as_tuple=True)[0]
        if sel.numel():
            out[sel] = simulate_raw(name, wld[sel], **kw)
    return out


def probe_transform(raw: Tensor, shape_idx: Tensor | None = None) -> Tensor:
    """Legacy `Load_Data_With_Labels` transform of a raw map to the differential channel.

    rot180 -> diff along columns (32 x 31) -> reverse each row for Step_R/Step_T ->
    repeat the last column to get 32 x 32. Works on (..., 32, 32).
    """
    r = torch.flip(raw, dims=(-2, -1))
    dfx = torch.diff(r, dim=-1)
    if shape_idx is not None:
        is_step = torch.zeros_like(shape_idx, dtype=torch.bool)
        for k in STEP_IDX:
            is_step |= shape_idx == k
        if is_step.any():
            dfx = torch.where(is_step[:, None, None], torch.flip(dfx, dims=(-1,)), dfx)
    return torch.cat([dfx, dfx[..., -1:]], dim=-1)


def np_gradient(x: Tensor, dim: int) -> Tensor:
    """torch equivalent of numpy.gradient (unit spacing, edge_order=1) along `dim`."""
    n = x.shape[dim]
    first = x.narrow(dim, 1, 1) - x.narrow(dim, 0, 1)
    last = x.narrow(dim, n - 1, 1) - x.narrow(dim, n - 2, 1)
    mid = (x.narrow(dim, 2, n - 2) - x.narrow(dim, 0, n - 2)) / 2.0
    return torch.cat([first, mid, last], dim=dim)


def gradient_magnitude(x: Tensor) -> Tensor:
    gy = np_gradient(x, -2)
    gx = np_gradient(x, -1)
    return torch.sqrt(gx ** 2 + gy ** 2)


def simulate_probe_map(shape_idx: Tensor, wld: Tensor, **kw) -> Tensor:
    """Differential probe map (channel 0 of the model input) for mixed shapes."""
    return probe_transform(simulate_raw_mixed(shape_idx, wld, **kw), shape_idx)
