"""Compact copy of the ectinv FEM library and a loader that builds a `FemDataset` from it.

The ectinv library (ectinv/reports/fem_library, 4800 files, ~4.5 GB) holds complex dBz/(mu0 K)
on a 129 x 129 grid (0.195 mm) at five heights. The compact file keeps the heights needed for
lift-offs of 0.5-1.0 mm and every second grid point (0.39 mm, still half the 0.78 mm sensor
pitch), ~0.5 GB, so the whole library fits on a shared GPU. `scripts/make_fem_compact.py`
writes it and reports the sampling error of the decimation.
"""

from __future__ import annotations

import numpy as np
import torch

from .constants import SHAPE_TO_IDX
from .fem_dataset import TIP_MARGIN_MM, FemDataset


def load_compact(path: str, device="cpu", dtype=torch.float32, tip_margin=None) -> FemDataset:
    z = np.load(path, allow_pickle=False)
    ds = FemDataset.__new__(FemDataset)
    keys = [(str(s), float(w), float(l), float(d)) for s, w, l, d in zip(z["shape"], z["W"], z["L"], z["D"])]
    ds.keys = keys
    cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
    ds.maps = torch.tensor(z["maps"], dtype=cdt, device=device)  # (G, nd, nh, nx, ny)
    ds.deltas = torch.tensor(z["deltas"], dtype=dtype, device=device)
    ds.heights = torch.tensor(z["heights"], dtype=dtype, device=device)
    ds.x = torch.tensor(z["x"], dtype=dtype, device=device)
    ds.y = torch.tensor(z["y"], dtype=dtype, device=device)
    ds.shape_idx = torch.tensor([SHAPE_TO_IDX[k[0]] for k in keys], device=device)
    ds.wld = torch.tensor([k[1:] for k in keys], dtype=dtype, device=device)
    ds.device, ds.dtype, ds.skipped = device, dtype, []
    ax = [sorted({k[a] for k in keys}) for a in (1, 2, 3)]
    lut = -np.ones((len(SHAPE_TO_IDX), *map(len, ax)), dtype=np.int64)
    for a, k in enumerate(keys):
        lut[SHAPE_TO_IDX[k[0]], ax[0].index(k[1]), ax[1].index(k[2]), ax[2].index(k[3])] = a
    if (lut < 0).any():
        raise ValueError("compact FEM library is not a full (shape, W, L, D) grid")
    ds.axes = [torch.tensor(v, dtype=dtype, device=device) for v in ax]
    ds.lut = torch.tensor(lut, device=device)
    tm = TIP_MARGIN_MM if tip_margin is None else tip_margin
    ds.tip_margin = torch.tensor([tm[n] if isinstance(tm, dict) else tm for n in SHAPE_TO_IDX], dtype=dtype, device=device)
    return ds
