"""Non-learned leave-one-crack-out baselines on the real 5 kHz scans (v2 labels).

median : W, D = median of the 9 training cracks; class = most frequent training class
1nn    : class and sizes of the nearest training scan (centred maps on the valid mask, L2)
The label-free physics template matching is in scripts/real_physics_check.py.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.data.real import load_real  # noqa: E402


def main() -> None:
    real = load_real(paths.real_path())
    sel = real.freq == 5000.0
    maps, cid, scls, swld = real.maps[sel], real.crack_id[sel], real.shape_idx[sel], real.wld[sel]
    m = maps[:, 1:, :-2]
    m = (m - m.mean((1, 2), keepdims=True)).reshape(len(m), -1)
    out = {}
    for name in ("median", "1nn"):
        rows = []
        for c in np.unique(cid):
            tr, te = cid != c, cid == c
            if name == "median":
                k = np.bincount(scls[tr][::2], minlength=5).argmax()  # one vote per crack
                w = np.median(swld[tr][::2], 0)
            else:
                d = ((m[te][:, None] - m[tr][None]) ** 2).sum(-1)  # (2, 18)
                j = np.argmin(d.min(0))
                k, w = scls[tr][j], swld[tr][j]
            rows.append((int(scls[te][0] == k), abs(w[0] - swld[te][0, 0]), abs(w[2] - swld[te][0, 2])))
        r = np.array(rows, dtype=float)
        out[name] = {"crack_acc": r[:, 0].mean(), "mae_W": r[:, 1].mean(), "mae_D": r[:, 2].mean()}
    phys = os.path.join(paths.REPO_ROOT, "reports", "04_du_lieu", "real_physics_check.json")
    if os.path.exists(phys):
        with open(phys) as f:
            p = json.load(f)
        for k in ("free_gain", "fixed_gain_loco"):
            out[f"physics_template_{k}"] = {kk: p[k][kk] for kk in ("crack_acc", "mae_W", "mae_D")}
    os.makedirs(os.path.join(paths.REPO_ROOT, "reports", "04_du_lieu"), exist_ok=True)
    with open(os.path.join(paths.REPO_ROOT, "reports", "04_du_lieu", "real_baselines.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        print(f"{k:32s} crack acc {v['crack_acc']:.2f}  mae W {v['mae_W']:.3f}  D {v['mae_D']:.3f}")


if __name__ == "__main__":
    main()
