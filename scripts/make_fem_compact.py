"""Build data/fem_lib_v1.npz from the ectinv FEM library (read-only) and check the decimation error.

uv run python scripts/make_fem_compact.py [--src ../ectinv/reports/fem_library]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.physics.fem_dataset import FemDataset  # noqa: E402
from pfl.physics.fem_lib import load_compact  # noqa: E402

HEIGHTS = (0.5, 0.75, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(paths.REPO_ROOT, "..", "ectinv", "reports", "fem_library"))
    ap.add_argument("--out", default=os.path.join(paths.data_dir(), "fem_lib_v1.npz"))
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.src, "*_delta*.npz")))
    groups, grid, hts = {}, None, None
    for p in files:
        z = np.load(p, allow_pickle=False)
        c = json.loads(str(z["meta"]))["crack"]
        key = (c["shape"], round(float(c["W"]), 3), round(float(c["L"]), 3), round(float(c["D"]), 3))
        groups.setdefault(key, {})[round(float(json.loads(str(z["meta"]))["delta_mm"]), 4)] = p
        if grid is None:
            grid, hts = (z["x"], z["y"]), z["heights"]
    deltas = sorted(max(groups.values(), key=len))
    keys = sorted(k for k, g in groups.items() if all(d in g for d in deltas))
    print(f"{len(files)} files, {len(groups)} geometries, {len(keys)} complete with deltas {deltas}", flush=True)
    hidx = [int(np.argmin(np.abs(hts - h))) for h in HEIGHTS]
    maps = np.empty((len(keys), len(deltas), len(hidx), len(grid[0][::2]), len(grid[1][::2])), dtype=np.complex64)
    for a_, k in enumerate(keys):
        for b, d in enumerate(deltas):
            maps[a_, b] = np.load(groups[k][d], allow_pickle=False)["dbz"][hidx][:, ::2, ::2]
    np.savez(a.out, maps=maps, deltas=np.array(deltas), heights=hts[hidx], x=grid[0][::2], y=grid[1][::2],
             shape=np.array([k[0] for k in keys]), W=np.array([k[1] for k in keys]), L=np.array([k[2] for k in keys]),
             D=np.array([k[3] for k in keys]))
    h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    print(f"wrote {a.out}: {maps.nbytes / 1e9:.2f} GB, sha256 {h}", flush=True)
    # decimation error: sensor-grid fields from the full and the compact library, random geometries
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sub = sorted({k[0] for k in keys})
    full = FemDataset(a.src, device=dev, heights=HEIGHTS, shapes=("Rectangular", "Step_T"))
    comp = load_compact(a.out, device=dev)
    g = torch.Generator().manual_seed(0)
    n = 64
    errs = []
    for shp in (1, 3):
        wld = torch.stack([0.3 + 1.2 * torch.rand(n, generator=g), 5 + 15 * torch.rand(n, generator=g),
                           0.25 + 3.25 * torch.rand(n, generator=g)], 1).to(dev)
        si = torch.full((n,), shp, device=dev)
        delta = (1.6 + 0.6 * torch.rand(n, generator=g)).to(dev)
        hh = (0.55 + 0.4 * torch.rand(n, generator=g)).to(dev)
        sh = (1.6 * torch.rand(n, 2, generator=g) - 0.8).to(dev)
        fa, _ = full.sensor_at(si, wld, delta, hh, sh)
        fb, _ = comp.sensor_at(si, wld, delta, hh, sh)
        errs.append(((fa - fb).abs().pow(2).sum((-2, -1)) / fa.abs().pow(2).sum((-2, -1))).sqrt().cpu().numpy())
    e = np.concatenate(errs)
    out = {"sha256": h, "n_geometries": len(keys), "deltas": deltas, "heights": [float(v) for v in hts[hidx]],
           "shapes": sub, "decimation_rel_l2": {"median": float(np.median(e)), "p95": float(np.quantile(e, 0.95)),
                                                "max": float(e.max())}}
    os.makedirs(os.path.join(paths.REPO_ROOT, "reports", "04_du_lieu"), exist_ok=True)
    with open(os.path.join(paths.REPO_ROOT, "reports", "04_du_lieu", "fem_compact_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
