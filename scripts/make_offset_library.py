"""Simulate a library on a grid offset by half a step in W, L and D (inverse-crime control).

The physics loss normally interpolates the same grid that generated the test maps, so the
forward model reproduces every test map exactly. With this library, no surrogate node
coincides with a data point and the forward model carries an interpolation error.
Writes data/sim_5k_offset.npz (raw_hz, shape_idx, wld).
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.physics.constants import D_RANGE, GRID_COUNTS, L_RANGE, SHAPES, W_RANGE  # noqa: E402
from pfl.physics.forward import simulate_raw  # noqa: E402


def offset_axis(lo: float, hi: float, n: int) -> np.ndarray:
    h = (hi - lo) / (n - 1)
    return lo - h / 2 + h * np.arange(n + 1)


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    axes = [offset_axis(*r, n) for r, n in zip((W_RANGE, L_RANGE, D_RANGE), GRID_COUNTS)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    raws, shp, wld = [], [], []
    t0 = time.perf_counter()
    for k, name in enumerate(SHAPES):
        w = torch.tensor(g, dtype=torch.float32, device=dev)
        out = torch.cat([simulate_raw(name, w[s:s + 512]) for s in range(0, len(w), 512)])
        raws.append(out.cpu().numpy())
        shp.append(np.full(len(g), k))
        wld.append(g)
        print(f"{name}: {len(g)} maps, {time.perf_counter() - t0:.0f}s", flush=True)
    np.savez_compressed(os.path.join(paths.data_dir(), "sim_5k_offset.npz"), raw_hz=np.concatenate(raws),
                        shape_idx=np.concatenate(shp), wld=np.concatenate(wld))


if __name__ == "__main__":
    main()
