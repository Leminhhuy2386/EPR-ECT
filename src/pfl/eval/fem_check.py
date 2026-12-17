"""Checks of FEM-generated maps against the real scans (shared by the dataset and library checks).

The operating point is the median of the leave-one-crack-out FEM fits (reports/fm_fem/folds.csv):
one skin depth and sensor height for the plate and a complex background beta per frequency. Each
real scan is compared with the map generated at its labelled geometry after a closed-form gain and
a 0.2 mm sensor-shift grid search; the score is the ROI 1 - R^2. Diagnostic only, no learning.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ..physics.constants import SHAPES

ROI = (slice(10, 22), slice(4, 28))
FREQS = (5000.0, 10000.0, 20000.0)
SHIFT_GRID_MM = np.arange(-1.6, 1.6001, 0.2)


@dataclass
class OperatingPoint:
    delta_5k: float
    lift_off: float
    beta: dict  # frequency (Hz) -> complex background, FEM map units

    @classmethod
    def from_folds(cls, folds_csv: str) -> "OperatingPoint":
        f = pd.read_csv(folds_csv)
        beta = {fr: complex(np.median(f[f"beta_{int(fr // 1000)}k_abs"]) * np.exp(1j * np.median(f[f"beta_{int(fr // 1000)}k_arg"])))
                for fr in FREQS}
        return cls(float(f.delta_5k.median()), float(f.lift_off.median()), beta)


def centred(maps: torch.Tensor, roi=ROI) -> torch.Tensor:
    """(n, 32, 32) -> centred vectors (n, m) over the ROI (roi=None: whole map)."""
    M = maps if roi is None else maps[:, roi[0], roi[1]]
    M = M.reshape(len(maps), -1)
    return M - M.mean(-1, keepdim=True)


def gain_free_resid(M: torch.Tensor, Y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Centred maps M (n, m) against Y (m,) or (n, m): 1 - R^2 after the best gain, and that gain."""
    Y = Y.expand_as(M)
    g = (M * Y).sum(-1) / (M * M).sum(-1).clamp_min(1e-30)
    return ((Y - g[:, None] * M) ** 2).sum(-1) / (Y * Y).sum(-1).clamp_min(1e-30), g


def inside_grid(ds, wld, tol: float = 1e-5) -> bool:
    return all(float(ds.axes[a][0]) - tol <= float(v) <= float(ds.axes[a][-1]) + tol for a, v in enumerate(wld))


def real_scan_residuals(ds, real, op: OperatingPoint, device) -> pd.DataFrame:
    """Best ROI 1 - R^2 of every real scan whose labelled geometry the dataset covers."""
    offs = torch.tensor(SHIFT_GRID_MM, dtype=torch.float32, device=device)
    shifts = torch.cartesian_prod(offs, offs)
    n = len(shifts)
    one = torch.ones(n, device=device)
    rows = []
    for i in range(len(real)):
        shape, wld = SHAPES[real.shape_idx[i]], real.wld[i]
        if not inside_grid(ds, wld):
            continue
        f = float(real.freq[i])
        sh = torch.full((n,), int(real.shape_idx[i]), device=device)
        w = torch.tensor(np.asarray(wld, dtype=np.float32), device=device).expand(n, 3)
        beta = torch.full((n,), op.beta[f], dtype=torch.complex64, device=device)
        x, valid = ds.synthesize_at(sh, w, f * one, op.delta_5k * one, op.lift_off * one, beta, one, shifts,
                                    beta_relative=False)
        if not bool(valid[0]):
            continue
        Y = centred(torch.tensor(real.maps[i], dtype=torch.float32, device=device)[None])[0]
        r, _ = gain_free_resid(centred(x), Y)
        # background relative to the crack field at this geometry (for the randomisation ranges)
        delta = torch.tensor([op.delta_5k * np.sqrt(5000.0 / f)], device=device)
        S, _ = ds.sensor_at(sh[:1], w[:1], delta, torch.tensor([op.lift_off], device=device),
                            torch.zeros(1, 2, device=device))
        rows.append({"file": real.filenames[i], "crack": int(real.crack_id[i]), "shape": shape,
                     "W": float(wld[0]), "L": float(wld[1]), "D": float(wld[2]), "freq_khz": f / 1000,
                     "resid": float(r.min()), "beta_rel": abs(op.beta[f]) / float(S.abs().max())})
    return pd.DataFrame(rows)
