"""TN1: Inference latency, grid-scaling, and Physics FT timing benchmark.

Runs a mandatory 2-layer equivalence check against `real_physics_check.json` (9/10 cracks)
and the reference unoptimized loop BEFORE timing anything. Enforces strict FP32 (TF32 disabled)
on CUDA and writes:
  - template_verification.json
  - latency.csv
  - latency_raw.json
  - manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from typing import Callable

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.data.features import FeatureConfig, real_inputs  # noqa: E402
from pfl.data.real import load_real  # noqa: E402
from pfl.data.sim import load_sim  # noqa: E402
from pfl.eval.template_search import (  # noqa: E402
    build_refined_library,
    compute_loco_gains_reference,
    load_base_library,
    score_scan_fixed_gain,
    score_scan_fixed_gain_unoptimized,
    verify_template_equivalence,
)
from pfl.finetune import (  # noqa: E402
    FtCfg,
    class_evidence,
    fit_temperature,
    fold_gain,
    load_pretrained,
)
from pfl.models.cnn import MultitaskCNN  # noqa: E402
from pfl.physics.library import LibrarySurrogate  # noqa: E402
from pfl.physics.measurement import valid_mask  # noqa: E402
from pfl.semisup import (  # noqa: E402
    GRID_TS,
    SimCfg,
    augment,
    load_sim_data,
    physics_loss,
    supervised_loss,
    to_input,
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_dev(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def time_fn(fn: Callable[[], None], dev: torch.device, n_warmup: int, n_runs: int) -> list[float]:
    """Return list of elapsed milliseconds per call after warmup with explicit CUDA sync."""
    for _ in range(n_warmup):
        fn()
    sync_dev(dev)
    times_ms = []
    for _ in range(n_runs):
        sync_dev(dev)
        t0 = time.perf_counter()
        fn()
        sync_dev(dev)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return times_ms


def summarise_times(times_ms: list[float], divisor: int = 1, min_runs_for_p95: int = 10) -> dict:
    arr = np.asarray(times_ms, dtype=np.float64) / float(divisor)
    n = int(len(arr))
    exploratory = n < min_runs_for_p95
    return {
        "n_runs": n,
        "median_ms": float(np.median(arr)),
        "p95_ms": float("nan") if exploratory else float(np.percentile(arr, 95)),
        "p95_exploratory": bool(exploratory),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def write_json_atomic(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def benchmark_physics_ft(
    checkpoint: str,
    sim,
    real,
    dev: torch.device,
    max_folds: int = 10,
    ft_steps: int = 400,
) -> tuple[list[dict], dict]:
    """Time each stage of Physics FT (`src/pfl/finetune.py`) separately per LOCO fold."""
    D = load_sim_data(SimCfg(arm="pinn_aug", percent=1.0, seed=0, device=str(dev)), dev, sim=sim)
    sel = real.freq == 5000.0
    maps = torch.tensor(real.maps[sel], dtype=torch.float32, device=dev)
    cid, scls, swld = real.crack_id[sel], real.shape_idx[sel], real.wld[sel]
    mask = valid_mask(device=dev)
    cracks = np.unique(cid)[:max_folds]
    ft_cfg = FtCfg(arm="ft_pinn", steps=ft_steps, device=str(dev))

    t_fold_gain, t_evidence_fold, t_temp, t_opt_fold = [], [], [], []
    for c in cracks:
        torch.manual_seed(int(c))
        gen = torch.Generator(device=dev).manual_seed(int(c))
        model, xs, pcfg = load_pretrained(checkpoint, dev)
        tr = np.where(cid != c)[0]
        x_real = xs.transform(real_inputs(maps, D.fcfg))
        y_cls_r = torch.tensor(scls[tr], device=dev)
        y_norm_r = torch.tensor(D.ts.transform(swld[tr]), dtype=torch.float32, device=dev)

        sync_dev(dev)
        t0 = time.perf_counter()
        g0 = fold_gain(D.surrogate, D.ts, maps[tr], y_cls_r, swld[tr], mask)
        sync_dev(dev)
        t1 = time.perf_counter()
        r_star = class_evidence(maps, D, g0, mask)
        sync_dev(dev)
        t2 = time.perf_counter()
        T = fit_temperature(r_star[tr], y_cls_r)
        q = torch.softmax(-r_star / T, 1)
        sync_dev(dev)
        t3 = time.perf_counter()

        opt = torch.optim.AdamW(model.parameters(), lr=ft_cfg.lr, weight_decay=ft_cfg.weight_decay)
        scfg = SimCfg(**pcfg)
        str_ = torch.tensor(D.split.train, device=dev)
        sun = torch.tensor(D.split.unlabeled, device=dev)
        for step in range(ft_cfg.steps):
            model.train()
            for gr in opt.param_groups:
                gr["lr"] = 0.5 * ft_cfg.lr * (1 + math.cos(math.pi * step / ft_cfg.steps))
            xr = xs.transform(real_inputs(augment(maps[tr], scfg, gen), D.fcfg))
            j = str_[torch.randint(len(str_), (ft_cfg.batch_sim,), generator=gen, device=dev)]
            xsim = to_input(augment(D.ch0[j], scfg, gen), D)
            logits, reg = model(torch.cat([xr, xsim]))
            loss = supervised_loss(logits, reg, torch.cat([y_cls_r, D.y_cls[j]]), torch.cat([y_norm_r, D.y_norm[j]]))
            ju = sun[torch.randint(len(sun), (ft_cfg.batch_sim_u,), generator=gen, device=dev)]
            ps, _ = physics_loss(model, D.X[ju], D.ch0[ju], D, scfg.prior_kl)
            lg_all, _ = model(x_real)
            kl = (q * (torch.log(q.clamp_min(1e-12)) - torch.log_softmax(lg_all, 1))).sum(1).mean()
            loss = loss + ft_cfg.alpha_sim * ps + ft_cfg.beta_real * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sync_dev(dev)
        t4 = time.perf_counter()

        t_fold_gain.append((t1 - t0) * 1000.0)
        t_evidence_fold.append((t2 - t1) * 1000.0)
        t_temp.append((t3 - t2) * 1000.0)
        t_opt_fold.append((t4 - t3) * 1000.0)

    n_scans = len(maps)
    rows = [
        {"device": str(dev), "method": "physics_ft_fold_gain", "unit": "ms/fold", "batch_size": len(tr),
         "n_templates": 33060, "n_pairs_per_scan": 0, **summarise_times(t_fold_gain, 1)},
        {"device": str(dev), "method": "physics_ft_class_evidence_fold", "unit": "ms/fold", "batch_size": n_scans,
         "n_templates": 33060, "n_pairs_per_scan": 33060 * 25, **summarise_times(t_evidence_fold, 1)},
        {"device": str(dev), "method": "physics_ft_class_evidence_per_scan", "unit": "ms/scan", "batch_size": n_scans,
         "n_templates": 33060, "n_pairs_per_scan": 33060 * 25, **summarise_times(t_evidence_fold, n_scans)},
        {"device": str(dev), "method": "physics_ft_fit_temperature", "unit": "ms/fold", "batch_size": len(tr),
         "n_templates": 33060, "n_pairs_per_scan": 0, **summarise_times(t_temp, 1)},
        {"device": str(dev), "method": f"physics_ft_adapt_{ft_steps}steps_fold", "unit": "ms/fold", "batch_size": n_scans,
         "n_templates": 33060, "n_pairs_per_scan": 0, **summarise_times(t_opt_fold, 1)},
    ]
    raw = {
        "folds_measured": [int(c) for c in cracks],
        "ft_steps": ft_steps,
        "fold_gain_ms": t_fold_gain,
        "class_evidence_fold_ms": t_evidence_fold,
        "fit_temperature_ms": t_temp,
        "adapt_fold_ms": t_opt_fold,
    }
    return rows, raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="Explicit path to pretrained model.pt")
    ap.add_argument("--reference-json", required=True, help="Path to real_physics_check.json")
    ap.add_argument("--out-dir", required=True, help="Output directory (e.g. outputs/runs/supplemental_latency)")
    ap.add_argument("--devices", nargs="+", default=None, help="Devices to benchmark (default: cuda cpu if cuda else cpu)")
    ap.add_argument("--gpu-warmup", type=int, default=20)
    ap.add_argument("--gpu-runs", type=int, default=100)
    ap.add_argument("--cpu-warmup", type=int, default=3)
    ap.add_argument("--cpu-runs", type=int, default=20)
    ap.add_argument("--cpu-template-runs", type=int, default=3)
    ap.add_argument("--physics-ft-folds", type=int, default=10)
    ap.add_argument("--physics-ft-steps", type=int, default=400)
    ap.add_argument("--skip-cpu-242k", action="store_true", help="Skip 242,535-template grid on CPU if slow")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test mode")
    a = ap.parse_args()

    # Enforce strict IEEE FP32 (TF32 disabled)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    tf32_matmul = bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False
    tf32_cudnn = bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else False

    if a.smoke:
        a.gpu_warmup, a.gpu_runs = 2, 5
        a.cpu_warmup, a.cpu_runs, a.cpu_template_runs = 1, 3, 1
        a.physics_ft_folds, a.physics_ft_steps = 1, 20
        a.skip_cpu_242k = True

    devices = a.devices or (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    os.makedirs(a.out_dir, exist_ok=True)

    sim_file = paths.sim_path(5, 1)
    real_file = paths.real_path()
    t_load0 = time.perf_counter()
    sim = load_sim(sim_file)
    real = load_real(real_file)
    load_data_s = time.perf_counter() - t_load0

    # 1. Mandatory 2-layer verification gate BEFORE timing
    ver_dev = torch.device("cuda" if "cuda" in devices and torch.cuda.is_available() else "cpu")
    print(f"[TN1] Running 2-layer template verification on {ver_dev}...", flush=True)
    verification = verify_template_equivalence(sim, real, a.reference_json, ver_dev)
    write_json_atomic(os.path.join(a.out_dir, "template_verification.json"), verification)
    print(
        f"[TN1] Verification PASSED: crack_acc={verification['summary_precomputed_l0']['crack_acc']:.3f} "
        f"max_full_diff={verification['max_abs_full_resid_diff']:.2e} "
        f"max_rc_diff={verification['max_abs_class_resid_diff']:.2e} "
        f"near_ties={len(verification['near_ties'])}",
        flush=True,
    )

    sel = real.freq == 5000.0
    cid, scls, swld = real.crack_id[sel], real.shape_idx[sel], real.wld[sel]
    grid_specs = [("grid_33060", (1, 1, 1)), ("grid_63365", (2, 1, 1)), ("grid_242535", (2, 2, 2))]
    if a.smoke:
        grid_specs = [("grid_33060", (1, 1, 1)), ("grid_63365", (2, 1, 1))]

    rows: list[dict] = []
    raw_all: dict = {"devices": {}, "library_build": {}, "physics_ft": {}}

    for dev_name in devices:
        dev = torch.device(dev_name)
        is_cuda = dev.type == "cuda"
        n_warm = a.gpu_warmup if is_cuda else a.cpu_warmup
        n_cnn = a.gpu_runs if is_cuda else a.cpu_runs
        n_tpl = (a.gpu_runs if a.gpu_runs <= 30 else 30) if is_cuda else a.cpu_template_runs
        print(f"[TN1] Benchmarking on {dev} (warmup={n_warm}, cnn_runs={n_cnn}, tpl_runs={n_tpl})...", flush=True)

        t_ck0 = time.perf_counter()
        model, xs, _ = load_pretrained(a.checkpoint, dev)
        model.eval()
        sync_dev(dev)
        load_ckpt_s = time.perf_counter() - t_ck0

        maps = torch.tensor(real.maps[sel], dtype=torch.float32, device=dev)
        fcfg_dummy = FeatureConfig("parity", border_null=True, smooth_sigma=0.0)
        x_all = xs.transform(real_inputs(maps, fcfg_dummy))
        x_one = x_all[:1]
        m_one = maps[:1]
        mask = valid_mask(device=dev)

        dev_raw = {"load_checkpoint_s": load_ckpt_s}

        # CNN forward (tensor ready) & end-to-end (B=1 and B=20)
        for bsz, x_in, m_in in ((1, x_one, m_one), (len(maps), x_all, maps)):
            with torch.no_grad():
                t_fwd = time_fn(lambda: model(x_in), dev, n_warm, n_cnn)

                def _e2e():
                    xi = xs.transform(real_inputs(m_in, fcfg_dummy))
                    lg, rg = model(xi)
                    cls = lg.argmax(1)
                    wn = MultitaskCNN.select_wld(rg, cls)
                    _ = GRID_TS.inverse(wn)

                t_e2e = time_fn(_e2e, dev, n_warm, n_cnn)

            mtype = "latency" if bsz == 1 else "throughput"
            rows.append({
                "device": str(dev), "method": f"cnn_forward_b{bsz}", "metric_type": mtype, "unit": "ms/scan", "batch_size": bsz,
                "n_templates": 0, "n_pairs_per_scan": 0, **summarise_times(t_fwd, bsz),
            })
            rows.append({
                "device": str(dev), "method": f"cnn_end_to_end_b{bsz}", "metric_type": mtype, "unit": "ms/scan", "batch_size": bsz,
                "n_templates": 0, "n_pairs_per_scan": 0, **summarise_times(t_e2e, bsz),
            })
            dev_raw[f"cnn_forward_b{bsz}_ms"] = t_fwd
            dev_raw[f"cnn_end_to_end_b{bsz}_ms"] = t_e2e

        # Base library & fold gains
        base_lib = load_base_library(sim, mask, dev)
        fold_g0, _, _ = compute_loco_gains_reference(
            maps, base_lib.lib, base_lib.shape_idx, base_lib.wld, cid, scls, swld, mask
        )
        g0_sample = float(fold_g0[0])

        # Reference unoptimized template search on 33,060 (EXACT same scope as precomputed l0: returns class + W/L/D)
        wld_base_t = torch.tensor(base_lib.wld, dtype=torch.float32, device=dev)

        def _tpl_unopt():
            r = score_scan_fixed_gain_unoptimized(maps[0], base_lib.lib, g0_sample, mask)
            rc = torch.stack([r[base_lib.shape_idx_t == k].min() for k in range(5)])
            j = r.argmin()
            _ = (rc.argmin(), wld_base_t[j])

        t_unopt = time_fn(_tpl_unopt, dev, min(n_warm, 3), n_tpl)
        rows.append({
            "device": str(dev), "method": "template_unoptimized_33060", "metric_type": "latency", "unit": "ms/scan", "batch_size": 1,
            "n_templates": len(base_lib.lib), "n_pairs_per_scan": len(base_lib.lib) * 25, **summarise_times(t_unopt, 1),
        })
        dev_raw["template_unoptimized_33060_ms"] = t_unopt

        # Grid scaling with precomputed l0
        sur = LibrarySurrogate(sim.raw_hz, sim.shape_idx, sim.wld, dev)
        for label, factors in grid_specs:
            if not is_cuda and label == "grid_242535" and a.skip_cpu_242k:
                print("[TN1] Skipping grid_242535 on CPU (--skip-cpu-242k)", flush=True)
                continue
            if factors == (1, 1, 1):
                glib = base_lib
            else:
                glib = build_refined_library(sur, factors, mask, dev)
            n_t = len(glib.lib)
            n_runs_grid = n_tpl if (is_cuda or n_t <= 65000) else max(1, min(2, n_tpl))
            wld_g_t = torch.tensor(glib.wld, dtype=torch.float32, device=dev)

            def _tpl_opt():
                r = score_scan_fixed_gain(maps[0], glib.l0, g0_sample, mask)
                rc = torch.stack([r[glib.shape_idx_t == k].min() for k in range(5)])
                j = r.argmin()
                _ = (rc.argmin(), wld_g_t[j])

            t_opt = time_fn(_tpl_opt, dev, min(n_warm, 3), n_runs_grid)
            rows.append({
                "device": str(dev), "method": f"template_precomputed_l0_{label}", "metric_type": "latency", "unit": "ms/scan", "batch_size": 1,
                "n_templates": n_t, "n_pairs_per_scan": n_t * 25, **summarise_times(t_opt, 1),
            })
            dev_raw[f"template_precomputed_l0_{label}_ms"] = t_opt
            raw_all["library_build"][f"{dev}_{label}"] = {
                "grid_shape": list(glib.grid_shape),
                "n_templates": n_t,
                "build_time_s": glib.build_time_s,
                "precompute_l0_time_s": glib.precompute_l0_time_s,
                "l0_memory_mb": float(glib.l0.numel() * glib.l0.element_size() / (1024 ** 2)),
            }
            if factors != (1, 1, 1):
                del glib
                if is_cuda:
                    torch.cuda.empty_cache()

        raw_all["devices"][str(dev)] = dev_raw

    # Physics FT timing (run on GPU if available else CPU)
    ft_dev = torch.device("cuda" if "cuda" in devices and torch.cuda.is_available() else devices[0])
    print(f"[TN1] Timing Physics FT stages on {ft_dev} ({a.physics_ft_folds} folds, {a.physics_ft_steps} steps)...", flush=True)
    ft_rows, ft_raw = benchmark_physics_ft(
        a.checkpoint, sim, real, ft_dev, max_folds=a.physics_ft_folds, ft_steps=a.physics_ft_steps
    )
    rows.extend(ft_rows)
    raw_all["physics_ft"] = ft_raw

    df = pd.DataFrame(rows)
    csv_tmp = os.path.join(a.out_dir, "latency.csv.tmp")
    df.to_csv(csv_tmp, index=False)
    os.replace(csv_tmp, os.path.join(a.out_dir, "latency.csv"))
    write_json_atomic(os.path.join(a.out_dir, "latency_raw.json"), raw_all)

    manifest = {
        "script": "scripts/benchmark_inference.py",
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "pack_sha256": os.environ.get("PFL_PACK_SHA256"),
        "command": " ".join(sys.argv),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "env_id": f"{(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')}|torch={torch.__version__}|cuda={torch.version.cuda or 'none'}",
        "tf32_matmul_allowed": tf32_matmul,
        "tf32_cudnn_allowed": tf32_cudnn,
        "config": {
            "devices": list(devices),
            "gpu_warmup": int(a.gpu_warmup),
            "gpu_runs": int(a.gpu_runs),
            "cpu_warmup": int(a.cpu_warmup),
            "cpu_runs": int(a.cpu_runs),
            "cpu_template_runs": int(a.cpu_template_runs),
            "physics_ft_folds": int(a.physics_ft_folds),
            "physics_ft_steps": int(a.physics_ft_steps),
            "skip_cpu_242k": bool(a.skip_cpu_242k),
            "smoke": bool(a.smoke),
        },
        "cnn_num_params": sum(p.numel() for p in MultitaskCNN(per_class_regression=True).parameters()),
        "load_data_s": load_data_s,
        "inputs": {
            "sim_5k_v1": {"path": sim_file, "sha256": sha256_file(sim_file)},
            "real_v2": {"path": real_file, "sha256": sha256_file(real_file)},
            "checkpoint": {"path": a.checkpoint, "sha256": sha256_file(a.checkpoint)},
            "reference_json": {"path": a.reference_json, "sha256": sha256_file(a.reference_json)},
        },
        "verification_passed": verification["passed"],
        "status": "completed",
    }
    write_json_atomic(os.path.join(a.out_dir, "manifest.json"), manifest)
    print(df[["device", "method", "unit", "n_templates", "median_ms", "p95_ms"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
