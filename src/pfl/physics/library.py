"""Differentiable surrogate of the forward model: trilinear interpolation of a simulated library.

The archive is a full grid (12 W x 19 L x 29 D per shape), so for parameters inside the grid
the probe map at any (W, L, D) is approximated by blending the 8 surrounding grid maps.
Gradients flow to (W, L, D) through the blending weights. Outside the grid the parameters are
clamped; use the exact model (`physics.forward`) for extrapolation.
"""

from __future__ import annotations

import numpy as np
import torch

from .forward import probe_transform

Tensor = torch.Tensor


class LibrarySurrogate:
    def __init__(self, raw_hz: np.ndarray, shape_idx: np.ndarray, wld: np.ndarray, device, dtype=torch.float32):
        self.axes = [np.unique(np.round(wld[:, j], 10)) for j in range(3)]
        nw, nl, nd = (len(a) for a in self.axes)
        n_shapes = int(shape_idx.max()) + 1
        maps = probe_transform(torch.tensor(raw_hz, dtype=dtype), torch.tensor(shape_idx)).numpy()
        np_dtype = np.float64 if dtype == torch.float64 else np.float32
        cube = np.full((n_shapes, nw, nl, nd, 32, 32), np.nan, dtype=np_dtype)
        iw = np.searchsorted(self.axes[0], np.round(wld[:, 0], 10))
        il = np.searchsorted(self.axes[1], np.round(wld[:, 1], 10))
        idd = np.searchsorted(self.axes[2], np.round(wld[:, 2], 10))
        cube[shape_idx, iw, il, idd] = maps
        if np.isnan(cube).any():
            raise ValueError("library is not a full grid")
        self.cube = torch.tensor(cube, device=device, dtype=dtype)
        self.lo = torch.tensor([a[0] for a in self.axes], device=device, dtype=dtype)
        self.step = torch.tensor([(a[-1] - a[0]) / (len(a) - 1) for a in self.axes], device=device, dtype=dtype)
        self.n = torch.tensor([nw, nl, nd], device=device)
        for a in self.axes:  # uniform spacing is assumed by the index arithmetic
            if not np.allclose(np.diff(a), np.diff(a)[0], rtol=1e-6):
                raise ValueError("non-uniform grid axis")

    def __call__(self, shape_idx: Tensor, wld: Tensor) -> Tensor:
        """(B,) shape classes, (B, 3) sizes in mm -> (B, 32, 32) probe maps."""
        u = (wld - self.lo) / self.step
        u = torch.minimum(torch.clamp(u, min=0.0), (self.n - 1).to(u.dtype))
        i0 = torch.minimum(torch.floor(u).long(), self.n - 2)
        t = u - i0.to(u.dtype)  # (B, 3) in [0, 1]
        out = 0
        for cw in (0, 1):
            for cl in (0, 1):
                for cd in (0, 1):
                    wt = ((t[:, 0] if cw else 1 - t[:, 0]) * (t[:, 1] if cl else 1 - t[:, 1])
                          * (t[:, 2] if cd else 1 - t[:, 2]))
                    m = self.cube[shape_idx, i0[:, 0] + cw, i0[:, 1] + cl, i0[:, 2] + cd]
                    out = out + wt[:, None, None] * m
        return out
