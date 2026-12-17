"""Aggregate TN2 & TN3 + Full Dipole 100% ablation runs using the shared strict validator."""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.eval.run_registry import (  # noqa: E402
    CORE_33_RUNS,
    current_provenance,
    env_id_from_provenance,
    sha256_file,
    validate_sim_run,
)
from pfl.semisup import SimCfg  # noqa: E402

PAIRED_COMPARISONS = (
    ("pinn", "pinn_hard", "soft_vs_hard"),
    ("pinn", "pinn_lab_epr", "unlabeled_vs_labeled_pool"),
    ("pinn", "sup", "epr_vs_sup"),
    ("pinn_lab_eq7", "pinn_legacy", "eq7_vs_legacy_residual"),
    ("pinn", "pinn_lab_eq7", "epr_unlabeled_vs_labeled_eq7"),
    ("pinn_aug", "pinn_aug_hard", "soft_aug_vs_hard_aug"),
    ("pinn_lab_eq7", "sup", "eq7_vs_sup_same_budget"),
)

METRICS = (
    "clean_acc",
    "clean_mae_W",
    "clean_mae_L",
    "clean_mae_D",
    "noisy_acc",
    "noisy_mae_W",
    "noisy_mae_L",
    "noisy_mae_D",
    "real_crack_acc_5k",
    "real_mae_W_5k",
    "real_mae_D_5k",
)


def write_json_atomic(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="supplemental_ablation", help="Study subdir under PFL_RUNS")
    ap.add_argument("--in-dir", default=None, help="Explicit study directory (overrides --study)")
    ap.add_argument("--expected-steps", type=int, default=12000)
    ap.add_argument("--require-strict-fp32", action="store_true", help="Reject runs whose provenance had TF32 enabled")
    ap.add_argument("--allow-mixed-env", action="store_true", help="Allow runs from different GPU/PyTorch/CUDA envs (still keeps paired deltas grouped by env_id)")
    ap.add_argument("--ignore-provenance", action="store_true", help="Do not enforce code/data hash match")
    a = ap.parse_args()

    study_dir = a.in_dir or os.path.join(paths.runs_dir(), a.study)
    cand_dirs = sorted(p for p in glob.glob(os.path.join(study_dir, "*")) if os.path.isdir(p))
    if not cand_dirs:
        raise FileNotFoundError(f"No run directories found in {study_dir}")

    lock_path = os.path.join(study_dir, "env_lock.json")
    env_lock = None
    if os.path.isfile(lock_path):
        with open(lock_path, encoding="utf-8") as f:
            env_lock = json.load(f)

    exp_prov = None
    if not a.ignore_provenance:
        exp_prov = current_provenance(strict_fp32=True if a.require_strict_fp32 else None)
        if env_lock is not None:
            exp_prov["env_id"] = env_lock.get("env_id", exp_prov["env_id"])
            exp_prov["gpu_name"] = env_lock.get("gpu_name")
            exp_prov["torch_version"] = env_lock.get("torch_version")
            exp_prov["cuda_version"] = env_lock.get("cuda_version")
        if a.require_strict_fp32:
            exp_prov["tf32_matmul_allowed"] = False
            exp_prov["tf32_cudnn_allowed"] = False

    rows = []
    present_keys: dict[tuple, str] = {}
    rejected_runs: list[dict] = []
    duplicate_keys: list[dict] = []

    for rdir in cand_dirs:
        rname = os.path.basename(rdir)
        ok_basic, reason_basic, saved = validate_sim_run(rdir, expected_cfg=None, expected_provenance=None, require_same_env=False)
        if not ok_basic or saved is None:
            rejected_runs.append({"run_dir": rname, "reason": reason_basic})
            continue
        cfg_d = saved["cfg"]
        exp_cfg = SimCfg(
            arm=cfg_d["arm"],
            percent=float(cfg_d["percent"]),
            seed=int(cfg_d["seed"]),
            steps=a.expected_steps,
            device=str(cfg_d.get("device", "auto")),
        )
        # Enforce locked env when env_lock.json exists and --allow-mixed-env is False;
        # when summarizing without env_lock.json, validate hashes/TF32 here and check uniform env_id across valid runs below.
        ok, reason, saved = validate_sim_run(
            rdir,
            expected_cfg=exp_cfg,
            expected_provenance=exp_prov,
            require_same_env=(env_lock is not None and not a.allow_mixed_env),
        )
        if not ok:
            rejected_runs.append({"run_dir": rname, "reason": reason})
            continue

        key = (cfg_d["arm"], float(cfg_d["percent"]), int(cfg_d["seed"]))
        if key in present_keys:
            duplicate_keys.append({"key": list(key), "first_dir": present_keys[key], "dup_dir": rname})
            continue
        present_keys[key] = rname

        tc, tn, rz = saved["test_clean"], saved["test_noisy"], saved["real_zero_shot"]
        prov = saved.get("provenance", {})
        run_env_id = prov.get("env_id") or env_id_from_provenance(prov)
        rows.append({
            "run_dir": rname,
            "arm": cfg_d["arm"],
            "percent": float(cfg_d["percent"]),
            "n_labels": int(saved["n_labels"]),
            "n_unlabeled": int(saved["n_unlabeled"]),
            "seed": int(cfg_d["seed"]),
            "steps": int(cfg_d["steps"]),
            "env_id": run_env_id,
            "gpu_name": prov.get("gpu_name"),
            "torch_version": prov.get("torch_version"),
            "cuda_version": prov.get("cuda_version"),
            "tf32_matmul_allowed": prov.get("tf32_matmul_allowed"),
            "clean_acc": float(tc["acc"]),
            "clean_mae_W": float(tc["mae_W"]),
            "clean_mae_L": float(tc["mae_L"]),
            "clean_mae_D": float(tc["mae_D"]),
            "noisy_acc": float(tn["acc"]),
            "noisy_mae_W": float(tn["mae_W"]),
            "noisy_mae_L": float(tn["mae_L"]),
            "noisy_mae_D": float(tn["mae_D"]),
            "real_crack_acc_5k": float(rz["crack_acc_5k"]),
            "real_mae_W_5k": float(rz["mae_W_5k"]),
            "real_mae_D_5k": float(rz["mae_D_5k"]),
            "train_time_s": float(saved["train_time_s"]),
        })

    if not rows:
        raise RuntimeError(f"No valid verified runs found in {study_dir}; rejected={rejected_runs}")

    df = pd.DataFrame(rows).sort_values(["env_id", "percent", "arm", "seed"]).reset_index(drop=True)
    unique_envs = sorted(df["env_id"].dropna().unique().tolist())
    single_env_ok = (len(unique_envs) == 1)

    sum_rows = []
    for (env_id, pct, n_lab, arm), grp in df.groupby(["env_id", "percent", "n_labels", "arm"], sort=True):
        entry = {"env_id": env_id, "percent": float(pct), "n_labels": int(n_lab), "arm": arm, "n_seeds": int(len(grp))}
        for m in METRICS:
            vals = grp[m].to_numpy(dtype=np.float64)
            entry[f"{m}_mean"] = float(np.mean(vals))
            entry[f"{m}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
        entry["train_time_s_mean"] = float(grp["train_time_s"].mean())
        sum_rows.append(entry)
    df_sum = pd.DataFrame(sum_rows)

    delta_rows = []
    # Pair strictly within the SAME (env_id, percent, seed) so different GPUs/PyTorch/CUDA are NEVER mixed
    for (env_id, pct), grp_p in df.groupby(["env_id", "percent"], sort=True):
        n_lab = int(grp_p["n_labels"].iloc[0])
        for arm_a, arm_b, label in PAIRED_COMPARISONS:
            ga = grp_p[grp_p["arm"] == arm_a].set_index("seed")
            gb = grp_p[grp_p["arm"] == arm_b].set_index("seed")
            common = sorted(set(ga.index).intersection(gb.index))
            if not common:
                continue
            for s in common:
                row = {
                    "env_id": env_id,
                    "comparison": label,
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "percent": float(pct),
                    "n_labels": n_lab,
                    "seed": int(s),
                }
                for m in METRICS:
                    row[f"delta_{m}"] = float(ga.loc[s, m] - gb.loc[s, m])
                delta_rows.append(row)
    df_delta = pd.DataFrame(delta_rows)

    for name, frame in (
        ("ablation_per_seed.csv", df),
        ("ablation_summary.csv", df_sum),
        ("ablation_paired_deltas.csv", df_delta),
    ):
        tmp = os.path.join(study_dir, name + ".tmp")
        frame.to_csv(tmp, index=False)
        os.replace(tmp, os.path.join(study_dir, name))

    missing_core = [
        f"{arm}_p{pct:g}_s{s}" for (arm, pct, s) in CORE_33_RUNS if (arm, pct, s) not in present_keys
    ]
    complete = (len(missing_core) == 0) and (len(duplicate_keys) == 0) and (single_env_ok or a.allow_mixed_env)
    status = "completed" if complete else ("mixed_env_error" if (not single_env_ok and not a.allow_mixed_env) else "partial")
    manifest = {
        "script": "scripts/summarize_ablation.py",
        "command": " ".join(sys.argv),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "study_dir": study_dir,
        "expected_steps": a.expected_steps,
        "pack_sha256": os.environ.get("PFL_PACK_SHA256"),
        "env_lock": env_lock,
        "unique_env_ids": unique_envs,
        "single_env_ok": single_env_ok,
        "n_valid_runs": int(len(df)),
        "n_rejected_runs": len(rejected_runs),
        "rejected_runs": rejected_runs,
        "duplicate_keys": duplicate_keys,
        "core_33_complete": complete,
        "missing_core_33_runs": missing_core,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "data_hashes": {
            "sim_5k_v1": sha256_file(paths.sim_path(5, 1)),
            "real_v2": sha256_file(paths.real_path()),
        },
        "caveat": (
            "Simulated dipole maps are generated via probe_transform (src/pfl/physics/forward.py:57), "
            "which flips columns for Step_R/Step_T using true class metadata, including for simulated test maps."
        ),
        "status": status,
    }
    write_json_atomic(os.path.join(study_dir, "manifest.json"), manifest)
    print(df_sum[["env_id", "n_labels", "arm", "n_seeds", "clean_acc_mean", "clean_mae_L_mean", "clean_mae_D_mean"]].to_string(index=False))
    if not single_env_ok:
        print(f"ERROR: multiple GPU/PyTorch/CUDA environments detected in {study_dir}: {unique_envs}", flush=True)
    if rejected_runs:
        print(f"WARNING: {len(rejected_runs)} invalid/rejected run dirs: {rejected_runs[:5]}", flush=True)
    if duplicate_keys:
        print(f"ERROR: duplicate (arm, percent, seed) keys detected: {duplicate_keys}", flush=True)
    if missing_core:
        print(f"WARNING: {len(missing_core)} core-33 runs still missing: {missing_core[:6]}...", flush=True)


if __name__ == "__main__":
    main()
