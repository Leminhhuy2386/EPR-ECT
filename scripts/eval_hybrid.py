"""TN5: Hybrid CNN-guided local 5-class template search with full-grid fallback.

Key design invariants (per SPEC_PRE_CODE_ANTI.md v3.1):
- Keeps ALL 5 shape classes during local search, using the CNN's 5x3 per-class size
  predictions directly from `model(x)` BEFORE class selection (never `semisup.predict()`).
- Uses the exact verified fixed-gain scorer from `src/pfl/eval/template_search.py`.
- Leak-free LOCO threshold: for each held-out crack c, recomputes full-grid residuals of
  the 18 training scans using THAT fold's single gain g0[c] (never reusing residuals
  computed with other folds' gains), then sets tau_fold[c] = quantile(train_resids, q).
- Aggregates ALL 5 class scores across scans via `per_crack_aggregate`.
- End-to-end latency timing ALWAYS runs preprocessing + CNN forward + local box + fallback
  live (never from cached predictions).
- Supports optional stratified dipole simulation test evaluation (`--sim-test-n 300`, clean
  & noisy) with fixed indices and perturbation seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.data.features import FeatureConfig, real_inputs, two_channel  # noqa: E402
from pfl.data.real import load_real  # noqa: E402
from pfl.data.sim import load_sim  # noqa: E402
from pfl.eval.metrics import classification, per_crack_aggregate, regression  # noqa: E402
from pfl.eval.template_search import (  # noqa: E402
    compute_loco_gains_reference,
    load_base_library,
    score_scan_fixed_gain,
    summarise_residuals,
    verify_template_equivalence,
)
from pfl.finetune import FtCfg, load_pretrained  # noqa: E402
from pfl.physics.constants import SHAPES  # noqa: E402
from pfl.physics.measurement import valid_mask  # noqa: E402
from pfl.semisup import (  # noqa: E402
    GRID_TS,
    SimCfg,
    augment,
    load_sim_data,
    predict_all_classes,
    supervised_loss,
    to_input,
)

Tensor = torch.Tensor


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sync_dev(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


@dataclass
class CubeLibrary:
    """5-class (C, nW, nL, nD, 32, 32) centered library for O(1) local box slicing."""

    l0_cube: Tensor  # (C, nW, nL, nD, 32, 32)
    l0_flat: Tensor  # (L, 32, 32) in cube order
    shape_idx_flat_t: Tensor  # (L,)
    wld_cube: np.ndarray  # (C, nW, nL, nD, 3)
    wld_flat: np.ndarray  # (L, 3)
    axes: list[np.ndarray]  # [W_ax, L_ax, D_ax]


def build_cube_library(sim, mask: Tensor, dev: torch.device) -> CubeLibrary:
    base = load_base_library(sim, mask, dev)
    axes = base.axes
    n_c, nw, nl, nd = base.grid_shape
    l0_cube = torch.empty((n_c, nw, nl, nd, 32, 32), dtype=torch.float32, device=dev)
    wld_cube = np.empty((n_c, nw, nl, nd, 3), dtype=np.float64)
    iw = np.searchsorted(axes[0], np.round(base.wld[:, 0], 10))
    il = np.searchsorted(axes[1], np.round(base.wld[:, 1], 10))
    idd = np.searchsorted(axes[2], np.round(base.wld[:, 2], 10))
    c_t = torch.tensor(base.shape_idx, dtype=torch.long, device=dev)
    iw_t = torch.tensor(iw, dtype=torch.long, device=dev)
    il_t = torch.tensor(il, dtype=torch.long, device=dev)
    id_t = torch.tensor(idd, dtype=torch.long, device=dev)
    l0_cube[c_t, iw_t, il_t, id_t] = base.l0
    wld_cube[base.shape_idx, iw, il, idd] = base.wld
    per_c = nw * nl * nd
    shape_idx_flat = np.repeat(np.arange(n_c, dtype=np.int64), per_c)
    return CubeLibrary(
        l0_cube=l0_cube,
        l0_flat=l0_cube.reshape(-1, 32, 32),
        shape_idx_flat_t=torch.tensor(shape_idx_flat, dtype=torch.long, device=dev),
        wld_cube=wld_cube,
        wld_flat=wld_cube.reshape(-1, 3),
        axes=axes,
    )


def nearest_axis_idx(val: float, ax: np.ndarray) -> int:
    return int(np.argmin(np.abs(ax - val)))


@torch.no_grad()
def compute_leak_free_fold_train_residuals(
    maps: Tensor,
    cid: np.ndarray,
    fold_g0: np.ndarray,
    clib: CubeLibrary,
    mask: Tensor,
) -> dict[int, np.ndarray]:
    """For each held-out crack c, recompute full-grid best residuals of the 18 train scans
    using ONLY that fold's single gain g0[c] (eliminates any cross-fold gain leakage).
    """
    out: dict[int, np.ndarray] = {}
    for c in np.unique(cid):
        c_int = int(c)
        te_idx = np.where(cid == c)[0]
        tr_idx = np.where(cid != c)[0]
        g0_c = float(fold_g0[te_idx[0]])
        tr_resids = np.empty(len(tr_idx), dtype=np.float64)
        for k, i_scan in enumerate(tr_idx):
            r_row = score_scan_fixed_gain(maps[i_scan], clib.l0_flat, g0_c, mask)
            tr_resids[k] = float(r_row.min().item())
        out[c_int] = tr_resids
    return out


def tau_for_fold(train_resids_by_crack: dict[int, np.ndarray], crack_id: int, fallback_q: float) -> float:
    return float(np.quantile(train_resids_by_crack[int(crack_id)], fallback_q))


@torch.no_grad()
def hybrid_search_one_scan(
    scan_map: Tensor,
    wld_5x3: np.ndarray,
    clib: CubeLibrary,
    g0: float,
    mask: Tensor,
    radii: tuple[int, int, int],
    tau_fold: float,
    boundary_fallback: bool = True,
) -> dict:
    """Local 5-class box search around CNN's 5x3 W/L/D with full-grid fallback."""
    n_c, nw, nl, nd = clib.l0_cube.shape[:4]
    rw, rl, rd = radii
    slices_meta = []
    boxes = []
    offset = 0
    for k in range(n_c):
        cw = nearest_axis_idx(float(wld_5x3[k, 0]), clib.axes[0])
        cl = nearest_axis_idx(float(wld_5x3[k, 1]), clib.axes[1])
        cd = nearest_axis_idx(float(wld_5x3[k, 2]), clib.axes[2])
        w0, w1 = max(0, cw - rw), min(nw - 1, cw + rw)
        l0_i, l1_i = max(0, cl - rl), min(nl - 1, cl + rl)
        d0, d1 = max(0, cd - rd), min(nd - 1, cd + rd)
        sub = clib.l0_cube[k, w0:w1 + 1, l0_i:l1_i + 1, d0:d1 + 1].reshape(-1, 32, 32)
        boxes.append(sub)
        slices_meta.append((offset, offset + len(sub), w0, w1, l0_i, l1_i, d0, d1))
        offset += len(sub)

    l0_local = torch.cat(boxes, dim=0)
    n_local = len(l0_local)
    r_local = score_scan_fixed_gain(scan_map, l0_local, g0, mask)

    rc = np.empty(n_c, dtype=np.float64)
    local_best_coords = []
    local_best_wld = np.empty((n_c, 3), dtype=np.float64)
    for k, (s, e, w0, w1, l0_i, l1_i, d0, d1) in enumerate(slices_meta):
        rk = r_local[s:e]
        rel = int(rk.argmin().item())
        rc[k] = float(rk[rel].item())
        bw, bl, bd = (w1 - w0 + 1), (l1_i - l0_i + 1), (d1 - d0 + 1)
        iw_rel, rem = divmod(rel, bl * bd)
        il_rel, id_rel = divmod(rem, bd)
        iw, il, idd = w0 + iw_rel, l0_i + il_rel, d0 + id_rel
        local_best_coords.append((iw, il, idd, w0, w1, l0_i, l1_i, d0, d1))
        local_best_wld[k] = clib.wld_cube[k, iw, il, idd]

    k_best = int(np.argmin(rc))
    best_r = float(rc[k_best])
    iw, il, idd, w0, w1, l0_i, l1_i, d0, d1 = local_best_coords[k_best]
    hit_boundary = (
        (iw == w0 and w0 > 0) or (iw == w1 and w1 < nw - 1)
        or (il == l0_i and l0_i > 0) or (il == l1_i and l1_i < nl - 1)
        or (idd == d0 and d0 > 0) or (idd == d1 and d1 < nd - 1)
    )
    high_resid = best_r > tau_fold
    fallback = bool((boundary_fallback and hit_boundary) or high_resid)
    n_candidates = n_local

    if fallback:
        r_full = score_scan_fixed_gain(scan_map, clib.l0_flat, g0, mask)
        n_candidates += len(clib.l0_flat)
        per_c = nw * nl * nd
        rc = np.array([float(r_full[k * per_c:(k + 1) * per_c].min().item()) for k in range(n_c)], dtype=np.float64)
        j_best = int(r_full.argmin().item())
        win_wld = clib.wld_flat[j_best].copy()
        best_r = float(r_full[j_best].item())
    else:
        win_wld = local_best_wld[k_best].copy()

    return {
        "rc": rc,
        "wld": win_wld,
        "best_resid": best_r,
        "fallback": fallback,
        "fallback_reason": (
            "boundary+resid" if (hit_boundary and high_resid)
            else "boundary" if hit_boundary
            else "resid" if high_resid
            else "none"
        ),
        "n_candidates": int(n_candidates),
    }


def train_ft_sup_fold(
    checkpoint: str,
    D,
    maps: Tensor,
    tr: np.ndarray,
    scls: np.ndarray,
    swld: np.ndarray,
    ft_cfg: FtCfg,
    crack_id: int,
    dev: torch.device,
):
    """Inductive supervised fine-tuning on one LOCO fold (train scans + sim replay only)."""
    torch.manual_seed(ft_cfg.seed * 100 + int(crack_id))
    gen = torch.Generator(device=dev).manual_seed(ft_cfg.seed * 100 + int(crack_id))
    model, xs, pcfg = load_pretrained(checkpoint, dev)
    scfg = SimCfg(**pcfg)
    y_cls_r = torch.tensor(scls[tr], device=dev)
    y_norm_r = torch.tensor(D.ts.transform(swld[tr]), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=ft_cfg.lr, weight_decay=ft_cfg.weight_decay)
    str_ = torch.tensor(D.split.train, device=dev)
    for step in range(ft_cfg.steps):
        model.train()
        for gr in opt.param_groups:
            gr["lr"] = 0.5 * ft_cfg.lr * (1 + math.cos(math.pi * step / ft_cfg.steps))
        xr = xs.transform(real_inputs(augment(maps[tr], scfg, gen), D.fcfg))
        j = str_[torch.randint(len(str_), (ft_cfg.batch_sim,), generator=gen, device=dev)]
        xsim = to_input(augment(D.ch0[j], scfg, gen), D)
        logits, reg = model(torch.cat([xr, xsim]))
        loss = supervised_loss(logits, reg, torch.cat([y_cls_r, D.y_cls[j]]), torch.cat([y_norm_r, D.y_norm[j]]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
    model.eval()
    return model, xs


@torch.no_grad()
def evaluate_real_config(
    source_name: str,
    pre_arm: str,
    protocol_label: str,
    seed: int,
    models_per_scan: list,
    xs_per_scan: list,
    fcfg: FeatureConfig,
    maps: Tensor,
    cid: np.ndarray,
    scls: np.ndarray,
    swld: np.ndarray,
    fold_g0: np.ndarray,
    train_resids_by_crack: dict[int, np.ndarray],
    rc_full: np.ndarray,
    summ_full: dict,
    clib: CubeLibrary,
    mask: Tensor,
    radii: tuple[int, int, int],
    fallback_q: float,
    dev: torch.device,
    time_repeats: int = 5,
    do_timing: bool = True,
    boundary_fallback: bool = True,
    cached_cnn_wld5: np.ndarray | None = None,
    cached_cnn_logits: np.ndarray | None = None,
) -> tuple[dict, list[dict]]:
    """Evaluate one real-LOCO config using leak-free fold thresholds and optional LIVE timing."""
    n_scans = len(maps)
    full_best_r = rc_full.min(axis=1)
    tau_per_scan = np.array([tau_for_fold(train_resids_by_crack, int(cid[i]), fallback_q) for i in range(n_scans)])

    rc_hyb = np.empty((n_scans, len(SHAPES)), dtype=np.float64)
    pw_hyb = np.empty((n_scans, 3), dtype=np.float64)
    pw_cnn = np.empty((n_scans, 3), dtype=np.float64)
    fallbacks, cand_counts, scan_times_ms, scan_rows = [], [], [], []

    for i in range(n_scans):
        if do_timing:
            if i == 0:
                xi = xs_per_scan[i].transform(real_inputs(maps[i:i + 1], fcfg))
                lg, rg = models_per_scan[i](xi)
                w5 = GRID_TS.inverse(rg[0].double().cpu().numpy())
                _ = hybrid_search_one_scan(
                    maps[i], w5, clib, float(fold_g0[i]), mask, radii, float(tau_per_scan[i]),
                    boundary_fallback=boundary_fallback,
                )
                sync_dev(dev)
            reps = []
            res = None
            for _ in range(time_repeats):
                sync_dev(dev)
                t0 = time.perf_counter()
                xi = xs_per_scan[i].transform(real_inputs(maps[i:i + 1], fcfg))
                lg, rg = models_per_scan[i](xi)
                w5 = GRID_TS.inverse(rg[0].double().cpu().numpy())
                res = hybrid_search_one_scan(
                    maps[i], w5, clib, float(fold_g0[i]), mask, radii, float(tau_per_scan[i]),
                    boundary_fallback=boundary_fallback,
                )
                sync_dev(dev)
                reps.append((time.perf_counter() - t0) * 1000.0)
            scan_times_ms.append(float(np.median(reps)))
            lg_np = lg[0].cpu().numpy()
        else:
            w5 = cached_cnn_wld5[i]
            lg_np = cached_cnn_logits[i]
            res = hybrid_search_one_scan(
                maps[i], w5, clib, float(fold_g0[i]), mask, radii, float(tau_per_scan[i]),
                boundary_fallback=boundary_fallback,
            )

        rc_hyb[i] = res["rc"]
        pw_hyb[i] = res["wld"]
        pw_cnn[i] = w5[int(np.argmax(lg_np))]
        fallbacks.append(res["fallback"])
        cand_counts.append(res["n_candidates"])
        class_retained = np.abs(res["rc"] - rc_full[i]) <= 1e-6

        scan_rows.append({
            "pre_arm": pre_arm,
            "source": source_name,
            "protocol": protocol_label,
            "seed": seed,
            "radii": f"{radii[0]},{radii[1]},{radii[2]}",
            "fallback_q": fallback_q,
            "boundary_fallback": bool(boundary_fallback),
            "scan_idx": int(i),
            "crack_id": int(cid[i]),
            "true_class": SHAPES[int(scls[i])],
            "pred_class_scan_hyb": SHAPES[int(np.argmin(res["rc"]))],
            "pred_class_scan_full": SHAPES[int(np.argmin(rc_full[i]))],
            "fallback": bool(res["fallback"]),
            "fallback_reason": res["fallback_reason"],
            "n_candidates": int(res["n_candidates"]),
            "tau_fold": float(tau_per_scan[i]),
            "best_resid_hyb": float(res["best_resid"]),
            "best_resid_full": float(full_best_r[i]),
            "all_5_classes_retained": bool(class_retained.all()),
            "n_classes_retained": int(class_retained.sum()),
            "pred_W_hyb": float(res["wld"][0]),
            "pred_L_hyb": float(res["wld"][1]),
            "pred_D_hyb": float(res["wld"][2]),
            "pred_W_cnn": float(pw_cnn[i, 0]),
            "pred_L_cnn": float(pw_cnn[i, 1]),
            "pred_D_cnn": float(pw_cnn[i, 2]),
        })

    cracks, cc_hyb, cw_hyb = per_crack_aggregate(cid, -rc_hyb, None, pw_hyb)
    _, _, cw_cnn_agg = per_crack_aggregate(cid, -rc_hyb, None, pw_cnn)
    tc = np.array([scls[cid == c][0] for c in cracks])
    tw = np.array([swld[cid == c][0] for c in cracks])
    full_pred_cls = np.array([SHAPES.index(p) for p in summ_full["pred"]])
    retained_mat = np.abs(rc_hyb - rc_full) <= 1e-6

    summary = {
        "domain": "real_5k_loco",
        "pre_arm": pre_arm,
        "source": source_name,
        "protocol": protocol_label,
        "seed": seed,
        "radii": f"{radii[0]},{radii[1]},{radii[2]}",
        "fallback_q": fallback_q,
        "boundary_fallback": bool(boundary_fallback),
        "crack_acc": float((cc_hyb == tc).mean()),
        "n_cracks_correct": int((cc_hyb == tc).sum()),
        "scan_acc": float((rc_hyb.argmin(1) == scls).mean()),
        "n_scans_correct": int((rc_hyb.argmin(1) == scls).sum()),
        "n_scans_timed": int(len(scan_times_ms)) if do_timing else 0,
        "agreement_crack_with_full": float((cc_hyb == full_pred_cls).mean()),
        "agreement_scan_class_with_full": float((rc_hyb.argmin(1) == rc_full.argmin(1)).mean()),
        "per_class_global_opt_retention": float(retained_mat.mean()),
        "all5_classes_retained_scan_rate": float(retained_mat.all(axis=1).mean()),
        "fallback_rate": float(np.mean(fallbacks)),
        "mean_candidates": float(np.mean(cand_counts)),
        "candidate_ratio_vs_full": float(np.mean(cand_counts) / len(clib.l0_flat)),
        "mae_W_hyb": float(np.abs(cw_hyb[:, 0] - tw[:, 0]).mean()),
        "mae_L_hyb": float(np.abs(cw_hyb[:, 1] - tw[:, 1]).mean()),
        "mae_D_hyb": float(np.abs(cw_hyb[:, 2] - tw[:, 2]).mean()),
        "mae_W_cnn_sizing": float(np.abs(cw_cnn_agg[:, 0] - tw[:, 0]).mean()),
        "mae_L_cnn_sizing": float(np.abs(cw_cnn_agg[:, 1] - tw[:, 1]).mean()),
        "mae_D_cnn_sizing": float(np.abs(cw_cnn_agg[:, 2] - tw[:, 2]).mean()),
        "median_ms_per_scan": float(np.median(scan_times_ms)) if scan_times_ms else float("nan"),
        "p95_ms_per_scan": float(np.percentile(scan_times_ms, 95)) if scan_times_ms else float("nan"),
        "mean_ms_per_scan": float(np.mean(scan_times_ms)) if scan_times_ms else float("nan"),
        "timed_live_end_to_end": bool(do_timing),
    }
    return summary, scan_rows


@torch.no_grad()
def evaluate_sim_hybrid(
    checkpoints: list[str],
    D,
    clib: CubeLibrary,
    mask: Tensor,
    radii: tuple[int, int, int],
    n_total: int,
    dev: torch.device,
    sample_seed: int = 2026,
    noise_seed: int = 123,
) -> tuple[list[dict], list[int]]:
    """Evaluate Hybrid on stratified dipole simulation test maps (clean & noisy) with paired live timing.

    Both full template search and hybrid are timed on the EXACT SAME stratified scan indices (`len(sel_idx)`),
    and simulated single-scan accuracy is reported explicitly in `scan_acc` (with `crack_acc = NaN`).
    """
    per_cls = max(1, n_total // len(SHAPES))
    rng = np.random.default_rng(sample_seed)
    idx_parts = []
    for k in range(len(SHAPES)):
        pool_k = D.split.test[D.shape_idx[D.split.test] == k]
        chosen = np.sort(rng.choice(pool_k, size=min(per_cls, len(pool_k)), replace=False))
        idx_parts.append(chosen)
    sel_idx = np.concatenate(idx_parts)
    sel_t = torch.tensor(sel_idx, dtype=torch.long, device=dev)
    y_cls = D.shape_idx[sel_idx]
    y_wld = D.wld[sel_idx]

    # Clean & noisy perturbed test maps (fixed perturbation seed = 123 matching semisup.eval_sim)
    gen_n = torch.Generator(device=dev).manual_seed(noise_seed)
    c_noisy = SimCfg(noise_rel=0.03, shift_px=1.0, gain_jitter=0.05)
    maps_by_cond = {
        "sim_test_clean": D.ch0[sel_t],
        "sim_test_noisy": augment(D.ch0[sel_t], c_noisy, gen_n),
    }
    fcfg = FeatureConfig("parity", border_null=True, smooth_sigma=0.0)
    rows = []

    for cond_name, m_set in maps_by_cond.items():
        n_maps = len(m_set)
        # Paired full template search on ALL n_maps (exact same stratified indices as hybrid)
        full_times = []
        full_rc = np.empty((n_maps, len(SHAPES)), dtype=np.float64)
        full_pred_cls = np.empty(n_maps, dtype=np.int64)
        full_pred_wld = np.empty((n_maps, 3), dtype=np.float64)
        _ = score_scan_fixed_gain(m_set[0], clib.l0_flat, 1.0, mask)
        sync_dev(dev)
        for i in range(n_maps):
            sync_dev(dev)
            t0 = time.perf_counter()
            r_full = score_scan_fixed_gain(m_set[i], clib.l0_flat, 1.0, mask)
            rc_i = torch.stack([r_full[clib.shape_idx_flat_t == k].min() for k in range(len(SHAPES))])
            j_best = int(r_full.argmin().item())
            sync_dev(dev)
            full_times.append((time.perf_counter() - t0) * 1000.0)
            rc_np = rc_i.cpu().numpy()
            full_rc[i] = rc_np
            full_pred_cls[i] = int(np.argmin(rc_np))
            full_pred_wld[i] = clib.wld_flat[j_best]

        full_med = float(np.median(full_times))
        full_p95 = float(np.percentile(full_times, 95))
        cls_full = classification(y_cls, full_pred_cls)
        reg_full = regression(y_wld, full_pred_wld)
        rows.append({
            "domain": cond_name,
            "pre_arm": "none",
            "source": "full_template",
            "protocol": f"reference_full_grid_sim_{n_maps}",
            "seed": -1,
            "radii": "full",
            "fallback_q": float("nan"),
            "boundary_fallback": False,
            "crack_acc": float("nan"),
            "n_cracks_correct": float("nan"),
            "scan_acc": cls_full["acc"],
            "n_scans_correct": int((full_pred_cls == y_cls).sum()),
            "n_scans_timed": int(n_maps),
            "agreement_crack_with_full": float("nan"),
            "agreement_scan_class_with_full": 1.0,
            "per_class_global_opt_retention": 1.0,
            "all5_classes_retained_scan_rate": 1.0,
            "fallback_rate": 0.0,
            "mean_candidates": float(len(clib.l0_flat)),
            "candidate_ratio_vs_full": 1.0,
            "mae_W_hyb": reg_full["mae_W"],
            "mae_L_hyb": reg_full["mae_L"],
            "mae_D_hyb": reg_full["mae_D"],
            "mae_W_cnn_sizing": float("nan"),
            "mae_L_cnn_sizing": float("nan"),
            "mae_D_cnn_sizing": float("nan"),
            "median_ms_per_scan": full_med,
            "p95_ms_per_scan": full_p95,
            "mean_ms_per_scan": float(np.mean(full_times)),
            "timed_live_end_to_end": True,
            "speedup_median": 1.0,
            "speedup_p95": 1.0,
        })

        tau_sim = 0.05 if cond_name == "sim_test_clean" else 0.15

        for ckpt in checkpoints:
            model, xs, pcfg = load_pretrained(ckpt, dev)
            model.eval()
            arm = f"{pcfg.get('arm', 'unknown')}_p{float(pcfg.get('percent', 1.0)):g}"
            seed = int(pcfg.get("seed", 0))
            pc_hyb = np.empty(n_maps, dtype=np.int64)
            rc_hyb = np.empty((n_maps, len(SHAPES)), dtype=np.float64)
            pw_hyb = np.empty((n_maps, 3), dtype=np.float64)
            pw_cnn = np.empty((n_maps, 3), dtype=np.float64)
            fallbacks, cands, times_ms = [], [], []
            # Single warm-up pass before timing paired n_maps
            xi0 = xs.transform(two_channel(m_set[0:1], fcfg, "sim"))
            lg0, rg0 = model(xi0)
            w50 = GRID_TS.inverse(rg0[0].double().cpu().numpy())
            _ = hybrid_search_one_scan(m_set[0], w50, clib, 1.0, mask, radii, tau_sim, boundary_fallback=True)
            sync_dev(dev)

            for i in range(n_maps):
                sync_dev(dev)
                t0 = time.perf_counter()
                xi = xs.transform(two_channel(m_set[i:i + 1], fcfg, "sim"))
                lg, rg = model(xi)
                w5 = GRID_TS.inverse(rg[0].double().cpu().numpy())
                res = hybrid_search_one_scan(m_set[i], w5, clib, 1.0, mask, radii, tau_sim, boundary_fallback=True)
                sync_dev(dev)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                rc_hyb[i] = res["rc"]
                pc_hyb[i] = int(np.argmin(res["rc"]))
                pw_hyb[i] = res["wld"]
                pw_cnn[i] = w5[int(lg[0].argmax().item())]
                fallbacks.append(res["fallback"])
                cands.append(res["n_candidates"])

            cls_m = classification(y_cls, pc_hyb)
            reg_h = regression(y_wld, pw_hyb)
            reg_c = regression(y_wld, pw_cnn)
            retained_mat = np.abs(rc_hyb - full_rc) <= 1e-6
            med_ms = float(np.median(times_ms))
            p95_ms = float(np.percentile(times_ms, 95))
            rows.append({
                "domain": cond_name,
                "pre_arm": arm,
                "source": "zero_shot",
                "protocol": f"sim_stratified_{n_maps}",
                "seed": seed,
                "radii": f"{radii[0]},{radii[1]},{radii[2]}",
                "fallback_q": float("nan"),
                "boundary_fallback": True,
                "crack_acc": float("nan"),
                "n_cracks_correct": float("nan"),
                "scan_acc": cls_m["acc"],
                "n_scans_correct": int((pc_hyb == y_cls).sum()),
                "n_scans_timed": int(n_maps),
                "agreement_crack_with_full": float("nan"),
                "agreement_scan_class_with_full": float((pc_hyb == full_pred_cls).mean()),
                "per_class_global_opt_retention": float(retained_mat.mean()),
                "all5_classes_retained_scan_rate": float(retained_mat.all(axis=1).mean()),
                "fallback_rate": float(np.mean(fallbacks)),
                "mean_candidates": float(np.mean(cands)),
                "candidate_ratio_vs_full": float(np.mean(cands) / len(clib.l0_flat)),
                "mae_W_hyb": reg_h["mae_W"],
                "mae_L_hyb": reg_h["mae_L"],
                "mae_D_hyb": reg_h["mae_D"],
                "mae_W_cnn_sizing": reg_c["mae_W"],
                "mae_L_cnn_sizing": reg_c["mae_L"],
                "mae_D_cnn_sizing": reg_c["mae_D"],
                "median_ms_per_scan": med_ms,
                "p95_ms_per_scan": p95_ms,
                "mean_ms_per_scan": float(np.mean(times_ms)),
                "timed_live_end_to_end": True,
                "speedup_median": full_med / med_ms,
                "speedup_p95": full_p95 / p95_ms,
            })
    return rows, [int(i) for i in sel_idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True, help="Pretrained model.pt paths (e.g. pinn_aug and/or sup)")
    ap.add_argument("--reference-json", required=True, help="Path to real_physics_check.json")
    ap.add_argument("--out-dir", required=True, help="Output directory (e.g. outputs/runs/supplemental_hybrid)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--prespecified-radii", default="2,2,3", help="Pre-specified box radii rW,rL,rD")
    ap.add_argument("--prespecified-q", type=float, default=0.95, help="Pre-specified leak-free train quantile")
    ap.add_argument("--ft-steps", type=int, default=400)
    ap.add_argument("--time-repeats", type=int, default=5)
    ap.add_argument("--sim-test-n", type=int, default=0, help="Optional stratified sim test count (e.g. 300 -> 60/class)")
    ap.add_argument("--skip-sweep", action="store_true", help="Only run pre-specified LOCO config")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test mode")
    a = ap.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else ("cpu" if a.device == "auto" else a.device))
    if a.smoke:
        a.ft_steps = 10
        a.time_repeats = 1
        a.skip_sweep = True

    os.makedirs(a.out_dir, exist_ok=True)
    sim_file = paths.sim_path(5, 1)
    real_file = paths.real_path()
    sim = load_sim(sim_file)
    real = load_real(real_file)

    ver = verify_template_equivalence(sim, real, a.reference_json, dev)
    sel = real.freq == 5000.0
    maps = torch.tensor(real.maps[sel], dtype=torch.float32, device=dev)
    cid, scls, swld = real.crack_id[sel], real.shape_idx[sel], real.wld[sel]
    mask = valid_mask(device=dev)
    clib = build_cube_library(sim, mask, dev)
    fcfg = FeatureConfig("parity", border_null=True, smooth_sigma=0.0)

    fold_g0 = np.array([rec["fold_g0"] for rec in ver["per_scan"]], dtype=np.float64)
    # Leak-free per-fold train residuals using THAT fold's single g0[c]
    train_resids_by_crack = compute_leak_free_fold_train_residuals(maps, cid, fold_g0, clib, mask)

    full_resid = torch.empty((len(maps), len(clib.l0_flat)), dtype=torch.float32, device=dev)
    full_times_ms = []
    for i in range(len(maps)):
        if i == 0:
            _ = score_scan_fixed_gain(maps[0], clib.l0_flat, float(fold_g0[0]), mask)
            sync_dev(dev)
        reps = []
        r_row = None
        for _ in range(a.time_repeats):
            sync_dev(dev)
            t0 = time.perf_counter()
            r_row = score_scan_fixed_gain(maps[i], clib.l0_flat, float(fold_g0[i]), mask)
            sync_dev(dev)
            reps.append((time.perf_counter() - t0) * 1000.0)
        full_resid[i] = r_row
        full_times_ms.append(float(np.median(reps)))

    summ_full, rc_full, _ = summarise_residuals(full_resid, clib.shape_idx_flat_t, clib.wld_flat, cid, scls, swld)
    full_median_ms = float(np.median(full_times_ms))
    full_p95_ms = float(np.percentile(full_times_ms, 95))
    assert summ_full["pred"] == ver["summary_precomputed_l0"]["pred"], "Cube library ordering mismatch!"

    pre_radii = tuple(int(x) for x in a.prespecified_radii.split(","))
    sweep_configs = [] if a.skip_sweep else [
        ((1, 1, 2), 0.95, True),
        ((2, 2, 3), 0.90, True),
        ((2, 2, 3), 0.95, True),
        ((2, 2, 3), 1.00, True),
        ((2, 3, 4), 0.95, True),
        ((3, 3, 5), 0.95, True),
        ((2, 2, 3), 0.95, False),
        ((2, 3, 4), 0.95, False),
        ((3, 3, 5), 0.95, False),
    ]

    summary_rows: list[dict] = []
    pred_rows: list[dict] = []
    ft_sup_cache_logits, ft_sup_cache_wld5, ft_sup_cache_meta = [], [], []
    sim_data_cache: dict[float, object] = {}

    summary_rows.append({
        "domain": "real_5k_loco",
        "pre_arm": "none",
        "source": "full_template",
        "protocol": "reference_full_grid",
        "seed": -1,
        "radii": "full",
        "fallback_q": float("nan"),
        "boundary_fallback": False,
        "crack_acc": summ_full["crack_acc"],
        "n_cracks_correct": int(round(summ_full["crack_acc"] * 10)),
        "scan_acc": float((rc_full.argmin(1) == scls).mean()),
        "n_scans_correct": int((rc_full.argmin(1) == scls).sum()),
        "n_scans_timed": int(len(maps)),
        "agreement_crack_with_full": 1.0,
        "agreement_scan_class_with_full": 1.0,
        "per_class_global_opt_retention": 1.0,
        "all5_classes_retained_scan_rate": 1.0,
        "fallback_rate": 0.0,
        "mean_candidates": float(len(clib.l0_flat)),
        "candidate_ratio_vs_full": 1.0,
        "mae_W_hyb": summ_full["mae_W"],
        "mae_L_hyb": summ_full["mae_L"],
        "mae_D_hyb": summ_full["mae_D"],
        "mae_W_cnn_sizing": float("nan"),
        "mae_L_cnn_sizing": float("nan"),
        "mae_D_cnn_sizing": float("nan"),
        "median_ms_per_scan": full_median_ms,
        "p95_ms_per_scan": full_p95_ms,
        "mean_ms_per_scan": float(np.mean(full_times_ms)),
        "timed_live_end_to_end": True,
        "speedup_median": 1.0,
        "speedup_p95": 1.0,
    })

    for s_idx, ckpt in enumerate(a.checkpoints):
        zs_model, zs_xs, pcfg = load_pretrained(ckpt, dev)
        zs_model.eval()
        pre_arm = f"{pcfg.get('arm', 'unknown')}_p{float(pcfg.get('percent', 1.0)):g}"
        pct = float(pcfg.get("percent", 1.0))
        seed = int(pcfg.get("seed", s_idx))
        if pct not in sim_data_cache:
            sim_data_cache[pct] = load_sim_data(SimCfg(arm=pcfg.get("arm", "sup"), percent=pct, seed=0, device=str(dev)), dev, sim=sim)
        D = sim_data_cache[pct]

        zs_models = [zs_model] * len(maps)
        zs_xss = [zs_xs] * len(maps)
        row, srows = evaluate_real_config(
            "zero_shot", pre_arm, "prespecified_loco", seed, zs_models, zs_xss, fcfg, maps, cid, scls, swld,
            fold_g0, train_resids_by_crack, rc_full, summ_full, clib, mask, pre_radii, a.prespecified_q, dev,
            time_repeats=a.time_repeats, do_timing=True, boundary_fallback=True,
        )
        row["speedup_median"] = full_median_ms / row["median_ms_per_scan"]
        row["speedup_p95"] = full_p95_ms / row["p95_ms_per_scan"]
        summary_rows.append(row)
        pred_rows.extend(srows)

        if sweep_configs:
            x_all = zs_xs.transform(real_inputs(maps, fcfg))
            lg_z, rg_z = predict_all_classes(zs_model, x_all)
            w5_z = GRID_TS.inverse(rg_z.double().cpu().numpy())
            lg_z_np = lg_z.cpu().numpy()
            for r_rad, q_val, b_fb in sweep_configs:
                srow, _ = evaluate_real_config(
                    "zero_shot", pre_arm, "development_sweep", seed, zs_models, zs_xss, fcfg, maps, cid, scls, swld,
                    fold_g0, train_resids_by_crack, rc_full, summ_full, clib, mask, r_rad, q_val, dev,
                    do_timing=False, boundary_fallback=b_fb, cached_cnn_wld5=w5_z, cached_cnn_logits=lg_z_np,
                )
                srow["speedup_median"] = float("nan")
                srow["speedup_p95"] = float("nan")
                summary_rows.append(srow)

        # Inductive Sup. FT LOCO (live end-to-end timing)
        ft_cfg = FtCfg(arm="ft_sup", steps=a.ft_steps, seed=seed, device=str(dev))
        ft_models = [None] * len(maps)
        ft_xss = [None] * len(maps)
        seed_lg = np.empty((len(maps), len(SHAPES)), dtype=np.float64)
        seed_w5 = np.empty((len(maps), len(SHAPES), 3), dtype=np.float64)
        for c in np.unique(cid):
            tr = np.where(cid != c)[0]
            te = np.where(cid == c)[0]
            m_f, xs_f = train_ft_sup_fold(ckpt, D, maps, tr, scls, swld, ft_cfg, int(c), dev)
            x_te = xs_f.transform(real_inputs(maps[te], fcfg))
            lg_f, rg_f = predict_all_classes(m_f, x_te)
            for idx_local, scan_i in enumerate(te):
                ft_models[scan_i] = m_f
                ft_xss[scan_i] = xs_f
                seed_lg[scan_i] = lg_f[idx_local].cpu().numpy()
                seed_w5[scan_i] = GRID_TS.inverse(rg_f[idx_local].double().cpu().numpy())
        ft_sup_cache_logits.append(seed_lg)
        ft_sup_cache_wld5.append(seed_w5)
        ft_sup_cache_meta.append(f"{pre_arm}_s{seed}")

        row_ft, srows_ft = evaluate_real_config(
            "ft_sup", pre_arm, "prespecified_loco", seed, ft_models, ft_xss, fcfg, maps, cid, scls, swld,
            fold_g0, train_resids_by_crack, rc_full, summ_full, clib, mask, pre_radii, a.prespecified_q, dev,
            time_repeats=a.time_repeats, do_timing=True, boundary_fallback=True,
        )
        row_ft["speedup_median"] = full_median_ms / row_ft["median_ms_per_scan"]
        row_ft["speedup_p95"] = full_p95_ms / row_ft["p95_ms_per_scan"]
        summary_rows.append(row_ft)
        pred_rows.extend(srows_ft)

        for r_rad, q_val, b_fb in sweep_configs:
            srow, _ = evaluate_real_config(
                "ft_sup", pre_arm, "development_sweep", seed, ft_models, ft_xss, fcfg, maps, cid, scls, swld,
                fold_g0, train_resids_by_crack, rc_full, summ_full, clib, mask, r_rad, q_val, dev,
                do_timing=False, boundary_fallback=b_fb, cached_cnn_wld5=seed_w5, cached_cnn_logits=seed_lg,
            )
            srow["speedup_median"] = float("nan")
            srow["speedup_p95"] = float("nan")
            summary_rows.append(srow)

    sim_test_indices = []
    if a.sim_test_n > 0:
        D_ref = next(iter(sim_data_cache.values()))
        sim_rows, sim_test_indices = evaluate_sim_hybrid(a.checkpoints, D_ref, clib, mask, pre_radii, a.sim_test_n, dev)
        summary_rows.extend(sim_rows)

    np.savez(
        os.path.join(a.out_dir, "ft_sup_preds.npz"),
        logits=np.stack(ft_sup_cache_logits, axis=0),
        wld_5x3=np.stack(ft_sup_cache_wld5, axis=0),
        labels=np.array(ft_sup_cache_meta),
        crack_id=cid,
        true_class=scls,
        true_wld=swld,
    )
    df_sum = pd.DataFrame(summary_rows)
    df_pred = pd.DataFrame(pred_rows)
    for fname, frame in (("hybrid_summary.csv", df_sum), ("hybrid_predictions.csv", df_pred)):
        tmp = os.path.join(a.out_dir, fname + ".tmp")
        frame.to_csv(tmp, index=False)
        os.replace(tmp, os.path.join(a.out_dir, fname))

    manifest = {
        "script": "scripts/eval_hybrid.py",
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "pack_sha256": os.environ.get("PFL_PACK_SHA256"),
        "command": " ".join(sys.argv),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "env_id": f"{(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')}|torch={torch.__version__}|cuda={torch.version.cuda or 'none'}",
        "tf32_matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False,
        "tf32_cudnn_allowed": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else False,
        "config": {
            "prespecified_radii": list(pre_radii),
            "prespecified_q": float(a.prespecified_q),
            "ft_steps": int(a.ft_steps),
            "time_repeats": int(a.time_repeats),
            "sim_test_n": int(a.sim_test_n),
            "skip_sweep": bool(a.skip_sweep),
            "smoke": bool(a.smoke),
        },
        "prespecified_radii": list(pre_radii),
        "prespecified_q": a.prespecified_q,
        "ft_steps": a.ft_steps,
        "sim_test_n": a.sim_test_n,
        "sim_test_indices": sim_test_indices,
        "inputs": {
            "sim_5k_v1": {"path": sim_file, "sha256": sha256_file(sim_file)},
            "real_v2": {"path": real_file, "sha256": sha256_file(real_file)},
            "reference_json": {"path": a.reference_json, "sha256": sha256_file(a.reference_json)},
            "checkpoints": [{"path": p, "sha256": sha256_file(p)} for p in a.checkpoints],
        },
        "notes": [
            "Leak-free LOCO thresholds: for held-out crack c, all 18 train residuals are recomputed with that fold's single gain g0[c].",
            "End-to-end latency includes preprocessing, CNN 5x3 forward, 5-class local box search, and fallback (no cache during timing).",
            "Simulated evaluation times BOTH full template search and hybrid on the exact same stratified scan indices and reports scan_acc separately from crack_acc.",
            "Rows with protocol='development_sweep' are sensitivity explorations on the 10 held-out cracks, not independent hyperparameter selection.",
        ],
        "status": "completed",
    }
    write_json_atomic(os.path.join(a.out_dir, "manifest.json"), manifest)
    show = df_sum[(df_sum["domain"] == "real_5k_loco") & df_sum["protocol"].isin(["reference_full_grid", "prespecified_loco"])]
    cols = ["pre_arm", "source", "seed", "crack_acc", "scan_acc", "agreement_crack_with_full",
            "per_class_global_opt_retention", "fallback_rate", "median_ms_per_scan", "p95_ms_per_scan", "speedup_median"]
    print(show[cols].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
