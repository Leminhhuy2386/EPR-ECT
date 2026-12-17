"""Verified fixed-gain dipole template search utilities (shared by TN1 latency & TN5 hybrid).

Conventions match `scripts/real_physics_check.py` verbatim so every benchmark and hybrid
experiment can be verified against `reports/04_du_lieu/real_physics_check.json` (9/10 cracks).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from ..eval.metrics import per_crack_aggregate
from ..physics.constants import SHAPES
from ..physics.forward import probe_transform
from ..physics.library import LibrarySurrogate
from ..physics.measurement import gain_offset_fit, valid_mask

Tensor = torch.Tensor
SHIFTS_25: tuple[tuple[int, int], ...] = tuple((a, b) for a in range(-2, 3) for b in range(-2, 3))


@dataclass
class GridLibrary:
    """Flattened dipole probe-map library plus precomputed masked-centered cache l0."""

    lib: Tensor  # (L, 32, 32)
    l0: Tensor  # (L, 32, 32), (lib - mean_mask(lib)) * mask
    shape_idx: np.ndarray  # (L,) int64
    shape_idx_t: Tensor  # (L,) int64 on device
    wld: np.ndarray  # (L, 3) float64
    axes: list[np.ndarray]  # [W_axis, L_axis, D_axis]
    class_offsets: np.ndarray  # (C,) start index if cube-ordered, else None
    grid_shape: tuple[int, int, int, int]  # (C, nW, nL, nD)
    build_time_s: float
    precompute_l0_time_s: float


def build_centered_library(lib: Tensor, mask: Tensor, chunk: int = 8192) -> Tensor:
    """Precompute l0 = (lib - mean_mask(lib)) * mask without modifying lib."""
    n = mask.sum()
    out = torch.empty_like(lib)
    for s in range(0, len(lib), chunk):
        blk = lib[s:s + chunk]
        ms = (blk * mask).sum((-2, -1)) / n
        out[s:s + chunk] = (blk - ms[:, None, None]) * mask
    return out


def load_base_library(sim, mask: Tensor, dev: torch.device) -> GridLibrary:
    """Build GridLibrary directly from archived `sim_5k_v1.npz` in original sample order."""
    t0 = time.perf_counter()
    si_t = torch.tensor(sim.shape_idx, dtype=torch.long, device=dev)
    lib = probe_transform(torch.tensor(sim.raw_hz, dtype=torch.float32, device=dev), si_t)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    l0 = build_centered_library(lib, mask)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t2 = time.perf_counter()
    axes = [np.unique(np.round(sim.wld[:, j], 10)) for j in range(3)]
    n_shapes = int(sim.shape_idx.max()) + 1
    return GridLibrary(
        lib=lib,
        l0=l0,
        shape_idx=np.asarray(sim.shape_idx, dtype=np.int64),
        shape_idx_t=si_t,
        wld=np.asarray(sim.wld, dtype=np.float64),
        axes=axes,
        class_offsets=np.array([], dtype=np.int64),
        grid_shape=(n_shapes, len(axes[0]), len(axes[1]), len(axes[2])),
        build_time_s=t1 - t0,
        precompute_l0_time_s=t2 - t1,
    )


def build_refined_library(
    surrogate: LibrarySurrogate,
    factors: tuple[int, int, int],
    mask: Tensor,
    dev: torch.device,
    chunk: int = 8192,
) -> GridLibrary:
    """Construct a refined uniform grid over the exact W/L/D domain via trilinear LibrarySurrogate.

    factors=(fw, fl, fd): factor=1 keeps original axis length n; factor=k inserts (k-1) evenly
    spaced points per interval so new axis length is k * (n - 1) + 1:
      (1, 1, 1) -> (12, 19, 29) =  33,060 templates
      (2, 1, 1) -> (23, 19, 29) =  63,365 templates
      (2, 2, 2) -> (23, 37, 57) = 242,535 templates
    """
    t0 = time.perf_counter()
    n_shapes = surrogate.cube.shape[0]
    axes = [
        np.linspace(float(ax[0]), float(ax[-1]), f * (len(ax) - 1) + 1)
        for ax, f in zip(surrogate.axes, factors)
    ]
    nw, nl, nd = (len(a) for a in axes)
    per_class = nw * nl * nd
    total = n_shapes * per_class
    ww, ll, dd = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    wld_one = np.stack([ww.ravel(), ll.ravel(), dd.ravel()], axis=1)  # (per_class, 3)
    wld_all = np.tile(wld_one, (n_shapes, 1))
    shape_idx = np.repeat(np.arange(n_shapes, dtype=np.int64), per_class)

    lib = torch.empty((total, 32, 32), dtype=torch.float32, device=dev)
    with torch.no_grad():
        for s in range(0, total, chunk):
            e = min(total, s + chunk)
            cls_t = torch.tensor(shape_idx[s:e], dtype=torch.long, device=dev)
            wld_t = torch.tensor(wld_all[s:e], dtype=torch.float32, device=dev)
            lib[s:e] = surrogate(cls_t, wld_t)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    l0 = build_centered_library(lib, mask)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t2 = time.perf_counter()
    return GridLibrary(
        lib=lib,
        l0=l0,
        shape_idx=shape_idx,
        shape_idx_t=torch.tensor(shape_idx, dtype=torch.long, device=dev),
        wld=wld_all,
        axes=axes,
        class_offsets=np.arange(n_shapes, dtype=np.int64) * per_class,
        grid_shape=(n_shapes, nw, nl, nd),
        build_time_s=t1 - t0,
        precompute_l0_time_s=t2 - t1,
    )


@torch.no_grad()
def compute_loco_gains_reference(
    maps: Tensor,
    lib: Tensor,
    sim_shape_idx: np.ndarray,
    sim_wld: np.ndarray,
    cid: np.ndarray,
    scls: np.ndarray,
    swld: np.ndarray,
    mask: Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact LOCO gain calibration from `scripts/real_physics_check.py:53-61`.

    Returns:
        fold_g0: (N,) median gain over training cracks (cid != cid[i]) for each scan i.
        g_true:  (N,) optimal gain of each scan at its nearest grid map & best roll shift.
        r_true:  (N,) residual of each scan at its nearest grid map & best roll shift.
    """
    span = sim_wld.max(0) - sim_wld.min(0)
    lab_idx = [
        int(np.argmin(np.where(sim_shape_idx == c, (((sim_wld - w) / span) ** 2).sum(1), np.inf)))
        for c, w in zip(scls, swld)
    ]
    lab_lib = lib[torch.tensor(lab_idx, dtype=torch.long, device=maps.device)]  # (N, 32, 32)
    r_mat = torch.empty((len(maps), len(SHIFTS_25)), dtype=torch.float32, device=maps.device)
    g_mat = torch.empty_like(r_mat)
    for k, (a, b) in enumerate(SHIFTS_25):
        m = torch.roll(maps, shifts=(a, b), dims=(-2, -1))
        g, _, r = gain_offset_fit(lab_lib, m, mask)
        r_mat[:, k] = r
        g_mat[:, k] = g
    kk = r_mat.argmin(1)
    idx_ar = torch.arange(len(maps), device=maps.device)
    g_true = g_mat[idx_ar, kk].cpu().numpy()
    r_true = r_mat[idx_ar, kk].cpu().numpy()
    fold_g0 = np.array([float(np.median(g_true[cid != cid[i]])) for i in range(len(maps))], dtype=np.float64)
    return fold_g0, g_true, r_true


@torch.no_grad()
def score_scan_fixed_gain_unoptimized(
    scan_map: Tensor,
    lib: Tensor,
    g0: float,
    mask: Tensor,
    chunk: int = 8192,
) -> Tensor:
    """Exact reference loop from `scripts/real_physics_check.py:62-70` (no precomputed l0)."""
    n = mask.sum()
    n_lib = len(lib)
    best = torch.full((n_lib,), float("inf"), dtype=torch.float32, device=scan_map.device)
    for a, b in SHIFTS_25:
        m = torch.roll(scan_map, shifts=(a, b), dims=(-2, -1))
        mm = (m * mask).sum() / n
        m0 = (m - mm) * mask
        tot = (m0 ** 2).sum()
        for s in range(0, n_lib, chunk):
            blk = lib[s:s + chunk]
            ms = (blk * mask).sum((-2, -1)) / n
            res = (m0[None] - g0 * (blk - ms[:, None, None])) * mask
            r = (res ** 2).sum((-2, -1)) / tot
            best[s:s + chunk] = torch.minimum(best[s:s + chunk], r)
    return best


@torch.no_grad()
def score_scan_fixed_gain(
    scan_map: Tensor,
    l0: Tensor,
    g0: float,
    mask: Tensor,
    chunk: int = 8192,
) -> Tensor:
    """Fast fixed-gain template search using precomputed masked-centered library `l0`."""
    n = mask.sum()
    n_lib = len(l0)
    best = torch.full((n_lib,), float("inf"), dtype=torch.float32, device=scan_map.device)
    for a, b in SHIFTS_25:
        m = torch.roll(scan_map, shifts=(a, b), dims=(-2, -1))
        mm = (m * mask).sum() / n
        m0 = (m - mm) * mask
        tot = (m0 ** 2).sum()
        for s in range(0, n_lib, chunk):
            res = m0[None] - g0 * l0[s:s + chunk]
            r = (res ** 2).sum((-2, -1)) / tot
            best[s:s + chunk] = torch.minimum(best[s:s + chunk], r)
    return best


@torch.no_grad()
def score_scan_fixed_gain_matmul(scan_map: Tensor, l0: Tensor, l0_norm2: Tensor, g0: float, mask: Tensor) -> Tensor:
    """Full 25-shift fixed-gain search via dot products; library norms are precomputed.

    FP32 cancellation may affect close matches; validate residuals and argmins against
    the direct implementation before interpreting benchmark or prediction results.
    """
    n = mask.sum()
    shifted = torch.stack([torch.roll(scan_map, (a, b), (-2, -1)) for a, b in SHIFTS_25])
    means = (shifted * mask).sum((-2, -1), keepdim=True) / n
    m0 = (shifted - means) * mask
    flat = m0.flatten(1)
    total = (flat * flat).sum(1)
    if (total <= 0).any():
        raise ValueError("Cannot score a scan with zero centered energy")
    dots = flat @ l0.flatten(1).T
    residuals = (total[:, None] - 2.0 * g0 * dots + (g0 * g0) * l0_norm2[None, :]) / total[:, None]
    return residuals.min(dim=0).values


@torch.no_grad()
def summarise_residuals(
    resid: Tensor,
    shape_idx_t: Tensor,
    wld_np: np.ndarray,
    cid: np.ndarray,
    scls: np.ndarray,
    swld: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Aggregate per-scan residuals (N, L) into crack-level metrics matching `real_physics_check.py`."""
    n_classes = len(SHAPES)
    rc = torch.stack([resid[:, shape_idx_t == k].min(1).values for k in range(n_classes)], dim=1)  # (N, C)
    best_idx = resid.argmin(1).cpu().numpy()
    pw = wld_np[best_idx]
    rc_np = rc.cpu().numpy()
    cracks, cc, cw = per_crack_aggregate(cid, -rc_np, None, pw)
    tc = np.array([scls[cid == c][0] for c in cracks])
    tw = np.array([swld[cid == c][0] for c in cracks])
    summary = {
        "crack_acc": float((cc == tc).mean()),
        "pred": [SHAPES[c] for c in cc],
        "true": [SHAPES[c] for c in tc],
        "mae_W": float(np.abs(cw[:, 0] - tw[:, 0]).mean()),
        "mae_L": float(np.abs(cw[:, 1] - tw[:, 1]).mean()),
        "mae_D": float(np.abs(cw[:, 2] - tw[:, 2]).mean()),
        "pred_W": cw[:, 0].tolist(),
        "pred_D": cw[:, 2].tolist(),
        "pred_L": cw[:, 1].tolist(),
        "median_best_resid": float(resid.min(1).values.median()),
    }
    return summary, rc_np, best_idx


@torch.no_grad()
def verify_template_equivalence(
    sim,
    real,
    reference_json_path: str,
    dev: torch.device,
    tol: float = 1e-6,
    tie_tol: float = 1e-7,
) -> dict:
    """Two-layer verification gate required before latency or hybrid benchmarking.

    Layer 1: compares aggregated fields against archived `real_physics_check.json` (9/10 cracks).
    Layer 2: compares per-scan outputs (g0, winning index, W/L/D, all 5 class residuals) between
             unoptimized reference loop and precomputed-l0 implementation, recording near-ties.
    """
    sel = real.freq == 5000.0
    maps = torch.tensor(real.maps[sel], dtype=torch.float32, device=dev)
    cid, scls, swld = real.crack_id[sel], real.shape_idx[sel], real.wld[sel]
    mask = valid_mask(device=dev)
    glib = load_base_library(sim, mask, dev)
    fold_g0, g_true, r_true = compute_loco_gains_reference(
        maps, glib.lib, glib.shape_idx, glib.wld, cid, scls, swld, mask
    )

    n_scans = len(maps)
    resid_ref = torch.empty((n_scans, len(glib.lib)), dtype=torch.float32, device=dev)
    resid_opt = torch.empty_like(resid_ref)
    for i in range(n_scans):
        resid_ref[i] = score_scan_fixed_gain_unoptimized(maps[i], glib.lib, float(fold_g0[i]), mask)
        resid_opt[i] = score_scan_fixed_gain(maps[i], glib.l0, float(fold_g0[i]), mask)

    summ_ref, rc_ref, idx_ref = summarise_residuals(resid_ref, glib.shape_idx_t, glib.wld, cid, scls, swld)
    summ_opt, rc_opt, idx_opt = summarise_residuals(resid_opt, glib.shape_idx_t, glib.wld, cid, scls, swld)

    max_abs_full_diff = float((resid_ref - resid_opt).abs().max().item())
    max_abs_rc_diff = float(np.abs(rc_ref - rc_opt).max())

    per_scan_records = []
    near_ties = []
    idx_mismatches = []
    for i in range(n_scans):
        top2 = torch.topk(resid_ref[i], k=2, largest=False).values.cpu().numpy()
        tie_gap = float(top2[1] - top2[0])
        rc_sorted = np.sort(rc_ref[i])
        class_tie_gap = float(rc_sorted[1] - rc_sorted[0])
        rec = {
            "scan_idx": int(i),
            "crack_id": int(cid[i]),
            "true_class": SHAPES[int(scls[i])],
            "fold_g0": float(fold_g0[i]),
            "ref_best_idx": int(idx_ref[i]),
            "opt_best_idx": int(idx_opt[i]),
            "ref_wld": [float(x) for x in glib.wld[idx_ref[i]]],
            "opt_wld": [float(x) for x in glib.wld[idx_opt[i]]],
            "ref_class_residuals": [float(x) for x in rc_ref[i]],
            "opt_class_residuals": [float(x) for x in rc_opt[i]],
            "max_abs_class_resid_diff": float(np.abs(rc_ref[i] - rc_opt[i]).max()),
            "template_tie_gap": tie_gap,
            "class_tie_gap": class_tie_gap,
        }
        per_scan_records.append(rec)
        if tie_gap < tie_tol or class_tie_gap < tie_tol:
            near_ties.append({"scan_idx": int(i), "crack_id": int(cid[i]), "template_tie_gap": tie_gap, "class_tie_gap": class_tie_gap})
        if int(idx_ref[i]) != int(idx_opt[i]):
            idx_mismatches.append({"scan_idx": int(i), "ref_idx": int(idx_ref[i]), "opt_idx": int(idx_opt[i]), "tie_gap": tie_gap})

    # Layer 1: compare available fields against archived JSON
    with open(reference_json_path, encoding="utf-8") as f:
        archived = json.load(f)
    arch_fg = archived["fixed_gain_loco"]
    json_diffs = {}
    for key in ("crack_acc", "mae_W", "mae_L", "mae_D", "median_best_resid"):
        json_diffs[key] = abs(float(summ_opt[key]) - float(arch_fg[key]))
    json_diffs["pred_L_max_abs"] = float(np.abs(np.array(summ_opt["pred_L"]) - np.array(arch_fg["pred_L"])).max())
    json_diffs["pred_D_max_abs"] = float(np.abs(np.array(summ_opt["pred_D"]) - np.array(arch_fg["pred_D"])).max())
    pred_exact_match = summ_opt["pred"] == arch_fg["pred"] and summ_ref["pred"] == arch_fg["pred"]
    layer1_ok = pred_exact_match and all(v <= tol for v in json_diffs.values())

    # Layer 2: per-scan ref vs precomputed-l0 equivalence
    non_tie_mismatches = [m for m in idx_mismatches if m["tie_gap"] >= tie_tol]
    layer2_ok = (max_abs_full_diff <= tol) and (max_abs_rc_diff <= tol) and (len(non_tie_mismatches) == 0)

    report = {
        "passed": bool(layer1_ok and layer2_ok),
        "layer1_archived_json_passed": bool(layer1_ok),
        "layer2_per_scan_ref_vs_opt_passed": bool(layer2_ok),
        "tolerance": tol,
        "tie_tolerance": tie_tol,
        "tie_break_rule": "PyTorch/NumPy argmin lowest library index (ascending order)",
        "max_abs_full_resid_diff": max_abs_full_diff,
        "max_abs_class_resid_diff": max_abs_rc_diff,
        "archived_json_diffs": json_diffs,
        "pred_exact_match": pred_exact_match,
        "near_ties": near_ties,
        "idx_mismatches": idx_mismatches,
        "summary_reference": summ_ref,
        "summary_precomputed_l0": summ_opt,
        "resid_at_label_median": float(np.median(r_true)),
        "per_scan": per_scan_records,
    }
    if not report["passed"]:
        raise AssertionError(
            f"Template equivalence verification failed: layer1={layer1_ok}, layer2={layer2_ok}, "
            f"max_full_diff={max_abs_full_diff:.2e}, max_rc_diff={max_abs_rc_diff:.2e}, "
            f"json_diffs={json_diffs}, non_tie_mismatches={non_tie_mismatches}"
        )
    return report
