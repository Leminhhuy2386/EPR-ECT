"""How much does the forward model say about the real 5 kHz scans? (label-free template matching)

For every real scan: residual 1 - R^2 against every library map, with integer shifts up to
+-2 px and (a) a free gain per scan or (b) one global gain. The global gain is fitted in a
leave-one-crack-out way (median of the other cracks' gains at their true labels), so the
held-out crack's label is never used for its own prediction.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.data.real import load_real  # noqa: E402
from pfl.data.sim import load_sim  # noqa: E402
from pfl.eval.metrics import per_crack_aggregate  # noqa: E402
from pfl.physics.constants import SHAPES  # noqa: E402
from pfl.physics.forward import probe_transform  # noqa: E402
from pfl.physics.measurement import gain_offset_fit, valid_mask  # noqa: E402


def main() -> None:
    dev = torch.device("cuda")
    sim = load_sim(paths.sim_path(5, 1))
    real = load_real(paths.real_path())
    sel = real.freq == 5000.0
    maps = torch.tensor(real.maps[sel], dtype=torch.float32, device=dev)
    cid, scls, swld = real.crack_id[sel], real.shape_idx[sel], real.wld[sel]
    lib = probe_transform(torch.tensor(sim.raw_hz, dtype=torch.float32, device=dev),
                          torch.tensor(sim.shape_idx, device=dev))
    mask = valid_mask(device=dev)
    shifts = [(a, b) for a in range(-2, 3) for b in range(-2, 3)]
    # residual / gain for every (scan, shift, library map)
    R = torch.empty((len(maps), len(shifts), len(lib)), device=dev)
    G = torch.empty_like(R)
    for k, (a, b) in enumerate(shifts):
        m = torch.roll(maps, shifts=(a, b), dims=(-2, -1))
        for s in range(0, len(lib), 2048):
            g, _, r = gain_offset_fit(lib[None, s:s + 2048], m[:, None], mask)
            R[:, k, s:s + 2048], G[:, k, s:s + 2048] = r, g
    out = {}
    # (a) free gain
    best = R.min(1).values  # (N, L)
    out["free_gain"] = summarise(best, sim, cid, scls, swld)
    # (b) global gain, LOCO: gain of each scan at its true label (best shift), median over other cracks
    # nearest grid map to the true label (W and D of the specimens are not on the simulation grid)
    span = sim.wld.max(0) - sim.wld.min(0)
    lab_idx = [int(np.argmin(np.where(sim.shape_idx == c, (((sim.wld - w) / span) ** 2).sum(1), np.inf)))
               for c, w in zip(scls, swld)]
    kk = R[torch.arange(len(maps)), :, lab_idx].argmin(1)
    g_true = G[torch.arange(len(maps)), kk, lab_idx].cpu().numpy()
    out["gain_at_label"] = {str(int(c)): float(g) for c, g in zip(cid, g_true)}
    resid_fixed = torch.empty_like(best)
    for i in range(len(maps)):
        g0 = float(np.median(g_true[cid != cid[i]]))
        for k, (a, b) in enumerate(shifts):
            m = torch.roll(maps[i], shifts=(a, b), dims=(-2, -1))
            n = mask.sum()
            mm = (m * mask).sum() / n
            ms = (lib * mask).sum((-2, -1)) / n
            res = ((m - mm) - g0 * (lib - ms[:, None, None])) * mask
            tot = (((m - mm) * mask) ** 2).sum()
            r = (res ** 2).sum((-2, -1)) / tot
            resid_fixed[i] = r if k == 0 else torch.minimum(resid_fixed[i], r)
    out["fixed_gain_loco"] = summarise(resid_fixed, sim, cid, scls, swld)
    out["resid_at_label_median"] = float(np.median(R[torch.arange(len(maps)), kk, lab_idx].cpu().numpy()))
    os.makedirs(os.path.join(paths.REPO_ROOT, "reports", "04_du_lieu"), exist_ok=True)
    with open(os.path.join(paths.REPO_ROOT, "reports", "04_du_lieu", "real_physics_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "gain_at_label"}, indent=1))


def summarise(resid: torch.Tensor, sim, cid, scls, swld) -> dict:
    """Per scan: best class = class of the best-fitting map; sizes = sizes of that map."""
    rc = torch.stack([resid[:, torch.tensor(sim.shape_idx == k, device=resid.device)].min(1).values
                      for k in range(len(SHAPES))], 1)  # (N, C)
    j = resid.argmin(1).cpu().numpy()
    pw = sim.wld[j]
    cracks, cc, cw = per_crack_aggregate(cid, -rc.cpu().numpy(), None, pw)
    tc = np.array([scls[cid == c][0] for c in cracks])
    tw = np.array([swld[cid == c][0] for c in cracks])
    return {"crack_acc": float((cc == tc).mean()), "pred": [SHAPES[c] for c in cc], "true": [SHAPES[c] for c in tc],
            "mae_W": float(np.abs(cw[:, 0] - tw[:, 0]).mean()), "mae_L": float(np.abs(cw[:, 1] - tw[:, 1]).mean()), "mae_D": float(np.abs(cw[:, 2] - tw[:, 2]).mean()),
            "pred_D": cw[:, 2].tolist(), "pred_L": cw[:, 1].tolist(), "median_best_resid": float(resid.min(1).values.median())}


if __name__ == "__main__":
    main()
