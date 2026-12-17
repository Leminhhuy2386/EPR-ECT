"""Sim2real pretraining on FEM-synthesised maps (reports/04_du_lieu/prereg_sim2real.md).

uv run python scripts/run_fem.py --arms sup pinn_aug --labels 230 2310 --seeds 0 1 2 --study fem_v1
Writes runs/<study>/<arm>_n<labels>_s<seed>/{result.json,history.csv,model.pt}; finished runs are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.fem_train import FemCfg, build_pools, fem_library, train_fem  # noqa: E402
from pfl.semisup import pick_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["sup", "pinn_aug"])
    ap.add_argument("--labels", nargs="+", type=int, default=[230])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--study", default="fem_v1")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    extra = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        extra[k] = type(getattr(FemCfg(), k))(v)
    dev = pick_device("auto")
    ds = fem_library(dev)
    pools = build_pools(ds, 42, dev)
    for n in a.labels:
        for seed in a.seeds:
            for arm in a.arms:
                name = f"{arm}_n{n}_s{seed}"
                out = os.path.join(paths.runs_dir(), a.study, name)
                if os.path.exists(os.path.join(out, "result.json")):
                    print(f"skip {name}", flush=True)
                    continue
                print(f"== {name}", flush=True)
                cfg = FemCfg(arm=arm, n_labels=n, seed=seed, steps=a.steps, device=str(dev), **extra)
                model, res, hist = train_fem(cfg, ds, pools, log=lambda s: print(s, flush=True))
                os.makedirs(out, exist_ok=True)
                hist.to_csv(os.path.join(out, "history.csv"), index=False)
                torch.save({"state": model.state_dict(), "cfg": res["cfg"], "scalers": res["scalers"]},
                           os.path.join(out, "model.pt"))
                with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as f:
                    json.dump(res, f, indent=1)
                t = res["test"]
                print(f"RESULT {name} acc {t['acc']:.4f} (5k {t['acc_5k']:.3f} 10k {t['acc_10k']:.3f} 20k "
                      f"{t['acc_20k']:.3f}) mae W/L/D {t['mae_W']:.3f}/{t['mae_L']:.3f}/{t['mae_D']:.3f} "
                      f"{res['train_time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
