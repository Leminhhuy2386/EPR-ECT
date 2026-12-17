"""Label-budget study on simulated maps.

uv run python scripts/run_sim.py --arms sup pinn --percents 1 --seeds 0 --steps 12000 --study sim_v1
Each run writes runs/<study>/<arm>_p<percent>_s<seed>/{result.json,history.csv,model.pt}.
Runs that already have a result.json are skipped, so the command can be re-issued after a stop.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.eval.run_registry import (  # noqa: E402
    CFG_MATCH_KEYS,
    current_provenance,
    invalidate_run_completion,
    load_or_lock_study_env,
    save_run_atomic,
    validate_sim_run,
)
from pfl.semisup import SimCfg, load_sim_data, pick_device, train_sim  # noqa: E402


def is_run_complete(
    out_dir: str,
    expected_cfg: SimCfg,
    expected_provenance: dict | None = None,
    require_same_env: bool = True,
) -> tuple[bool, str]:
    ok, reason, _ = validate_sim_run(
        out_dir,
        expected_cfg=expected_cfg,
        expected_provenance=expected_provenance,
        require_same_env=require_same_env,
    )
    return ok, reason


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["sup", "pinn"])
    ap.add_argument("--percents", nargs="+", type=float, default=[1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--study", default="sim_v1")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--strict-fp32", action="store_true", help="disable TF32 on CUDA for strict IEEE FP32")
    ap.add_argument("--require-cuda", action="store_true", help="fail fast if CUDA GPU is unavailable")
    ap.add_argument("--allow-mixed-env", action="store_true", help="allow resuming/mixing runs across different GPU/PyTorch/CUDA envs")
    ap.add_argument("--ignore-provenance", action="store_true", help="skip code/data/TF32/env provenance check on resume")
    ap.add_argument("--set", nargs="*", default=[], help="extra SimCfg overrides key=value")
    a = ap.parse_args()
    if a.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("--require-cuda was set, but no CUDA GPU is available in this session.")
    if a.strict_fp32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    prov = current_provenance(strict_fp32=a.strict_fp32)
    study_dir = os.path.join(paths.runs_dir(), a.study)
    if not a.ignore_provenance:
        locked = load_or_lock_study_env(study_dir, prov, allow_mixed_env=a.allow_mixed_env)
        if not a.allow_mixed_env:
            print(f"[env_lock] Study '{a.study}' locked to [{locked['env_id']}]", flush=True)
    check_prov = None if a.ignore_provenance else prov
    extra = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        t = type(getattr(SimCfg(), k))
        extra[k] = (v.lower() in ("1", "true", "yes")) if t is bool else t(v)
    dev = pick_device(a.device)
    for p in a.percents:
        D = None
        for seed in a.seeds:
            for arm in a.arms:
                name = f"{arm}_p{p:g}_s{seed}"
                out = os.path.join(study_dir, name)
                cfg = SimCfg(arm=arm, percent=p, seed=seed, steps=a.steps, device=str(dev), **extra)
                done, reason = is_run_complete(
                    out, cfg, expected_provenance=check_prov, require_same_env=not a.allow_mixed_env
                )
                if done:
                    print(f"skip {name}", flush=True)
                    continue
                if os.path.exists(out) and os.listdir(out):
                    print(f"rerun {name} (invalid/incomplete: {reason})", flush=True)
                    invalidate_run_completion(out)
                D = D or load_sim_data(cfg, dev)
                print(f"== {name}: {len(D.split.train)} labels, {len(D.split.unlabeled)} unlabelled", flush=True)
                model, res, hist = train_sim(cfg, D, log=lambda s: print(s, flush=True))
                save_run_atomic(out, hist, model, res, provenance=prov)
                tc, tn, rz = res["test_clean"], res["test_noisy"], res["real_zero_shot"]
                print(f"RESULT {name} clean acc {tc['acc']:.4f} mae W/L/D {tc['mae_W']:.3f}/{tc['mae_L']:.3f}/"
                      f"{tc['mae_D']:.3f} | noisy acc {tn['acc']:.4f} mae D {tn['mae_D']:.3f} | real5k crack acc "
                      f"{rz['crack_acc_5k']:.2f} | {res['train_time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
