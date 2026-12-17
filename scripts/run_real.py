"""Leave-one-crack-out fine-tuning on the real 5 kHz scans from simulation-pretrained runs.

uv run python scripts/run_real.py --pre-study sim_v1 --pre-arms sup pinn --percent 1 --seeds 0 1 2 \
    --ft-arms ft_sup ft_pinn --study real_v1
Writes runs/<study>/<pre_arm>_p<percent>_s<seed>__<ft_arm>/{folds.csv,summary.json}.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.finetune import FtCfg, run_lodo  # noqa: E402
from pfl.semisup import SimCfg, load_sim_data, pick_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre-study", default="sim_v1")
    ap.add_argument("--pre-arms", nargs="+", default=["sup", "pinn"])
    ap.add_argument("--percent", type=float, default=1.0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--ft-arms", nargs="+", default=["ft_sup", "ft_pinn"])
    ap.add_argument("--study", default="real_v1")
    ap.add_argument("--strict-fp32", action="store_true", help="disable TF32 on CUDA for strict IEEE FP32")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    import torch
    if a.strict_fp32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    extra = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        extra[k] = type(getattr(FtCfg(), k))(v)
    dev = pick_device("auto")
    D = load_sim_data(SimCfg(percent=a.percent), dev)
    for seed in a.seeds:
        for pa in a.pre_arms:
            pre = os.path.join(paths.runs_dir(), a.pre_study, f"{pa}_p{a.percent:g}_s{seed}", "model.pt")
            for fa in a.ft_arms:
                name = f"{pa}_p{a.percent:g}_s{seed}__{fa}"
                out = os.path.join(paths.runs_dir(), a.study, name)
                folds_p = os.path.join(out, "folds.csv")
                summ_p = os.path.join(out, "summary.json")
                if os.path.isfile(folds_p) and os.path.getsize(folds_p) > 0 and os.path.isfile(summ_p) and os.path.getsize(summ_p) > 0:
                    try:
                        with open(summ_p, encoding="utf-8") as f:
                            json.load(f)
                        print(f"skip {name}", flush=True)
                        continue
                    except Exception:
                        pass
                print(f"== {name}", flush=True)
                df, summ = run_lodo(pre, D, FtCfg(arm=fa, seed=seed, **extra), log=lambda s: print(s, flush=True))
                summ["pretrained"] = pre
                summ["tf32_matmul_allowed"] = bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False
                os.makedirs(out, exist_ok=True)
                if os.path.exists(summ_p):
                    os.remove(summ_p)
                f_tmp = folds_p + ".tmp"
                s_tmp = summ_p + ".tmp"
                df.to_csv(f_tmp, index=False)
                os.replace(f_tmp, folds_p)
                with open(s_tmp, "w", encoding="utf-8") as f:
                    json.dump(summ, f, indent=1)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(s_tmp, summ_p)
                print(f"RESULT {name} crack acc {summ['crack_acc']:.2f} mae W {summ['mae_W']:.3f} "
                      f"D {summ['mae_D']:.3f} L {summ['mae_L']:.2f}", flush=True)


if __name__ == "__main__":
    main()
