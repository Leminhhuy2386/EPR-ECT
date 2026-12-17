"""LOCO fine-tuning on the 40 real scans from FEM-pretrained runs (reports/04_du_lieu/prereg_sim2real.md).

uv run python scripts/run_fem_real.py --pre-study fem_v1 --pre-arms sup pinn_aug --labels 230 --seeds 0 1 2 \
    --ft-arms zero_shot ft_sup ft_pinn ft_pinn_kl --study fem_real_v1
uv run python scripts/run_fem_real.py --ft-arms physics_only --study fem_real_v1
Writes runs/<study>/<pre>__<ft>/{folds.csv,summary.json}; finished configurations are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.fem_finetune import FemFtCfg, run_lodo  # noqa: E402
from pfl.fem_train import build_pools, fem_library  # noqa: E402
from pfl.semisup import pick_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre-study", default="fem_v1")
    ap.add_argument("--pre-arms", nargs="+", default=["sup", "pinn_aug"])
    ap.add_argument("--labels", nargs="+", type=int, default=[230])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--ft-arms", nargs="+", default=["ft_sup", "ft_pinn"])
    ap.add_argument("--study", default="fem_real_v1")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    extra = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        extra[k] = type(getattr(FemFtCfg(), k))(v)
    dev = pick_device("auto")
    ds = fem_library(dev)
    pools = build_pools(ds, 42, dev)
    jobs = []
    for fa in a.ft_arms:
        if fa == "physics_only":
            jobs.append(("physics_only", None, fa, 0))
            continue
        for n in a.labels:
            for seed in a.seeds:
                for pa in a.pre_arms:
                    pre = f"{pa}_n{n}_s{seed}"
                    jobs.append((f"{pre}__{fa}", os.path.join(paths.runs_dir(), a.pre_study, pre, "model.pt"), fa, seed))
    for name, pre, fa, seed in jobs:
        out = os.path.join(paths.runs_dir(), a.study, name)
        if os.path.exists(os.path.join(out, "summary.json")):
            print(f"skip {name}", flush=True)
            continue
        print(f"== {name}", flush=True)
        df, summ = run_lodo(pre, ds, pools, FemFtCfg(arm=fa, seed=seed, **extra), log=lambda s: print(s, flush=True))
        os.makedirs(out, exist_ok=True)
        df.to_csv(os.path.join(out, "folds.csv"), index=False)
        with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summ, f, indent=1)
        print(f"RESULT {name} crack acc all {summ['crack_acc_all']:.2f} 5k {summ['crack_acc_5k']:.2f} | "
              f"mae W {summ['mae_W_all']:.3f} D {summ['mae_D_all']:.3f} L {summ['mae_L_all']:.2f} "
              f"(5k: W {summ['mae_W_5k']:.3f} D {summ['mae_D_5k']:.3f})", flush=True)


if __name__ == "__main__":
    main()
