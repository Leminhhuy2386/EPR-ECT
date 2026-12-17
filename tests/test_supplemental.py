"""Unit & smoke checks for supplemental experiments (TN1, TN2, TN3, TN5)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pfl import paths
from pfl.data.real import load_real
from pfl.data.sim import load_sim
from pfl.eval.template_search import verify_template_equivalence
from pfl.models.cnn import MultitaskCNN
from pfl.semisup import (
    SimCfg,
    hard_physics_loss,
    labeled_eq7_physics_loss,
    legacy_physics_loss,
    load_sim_data,
    train_sim,
)


def _load_script_module(script_name: str, mod_name: str):
    import sys

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    mod_path = os.path.join(root, "scripts", script_name)
    spec = importlib.util.spec_from_file_location(mod_name, mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_run_sim_module():
    return _load_script_module("run_sim.py", "run_sim_mod")


def _find_reference_json() -> str | None:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    for rel in (
        os.path.join("reports", "04_du_lieu", "real_physics_check.json"),
        os.path.join("reference", "real_physics_check.json"),
    ):
        cand = os.path.join(root, rel)
        if os.path.isfile(cand):
            return cand
    return None


@pytest.fixture(scope="module")
def sim_data_cpu():
    if not os.path.isfile(paths.sim_path(5, 1)):
        pytest.skip("sim_5k_v1.npz not found in PFL_DATA")
    return load_sim_data(SimCfg(percent=0.25), torch.device("cpu"))


def test_hard_physics_loss_gradient_paths(sim_data_cpu):
    """Verify argmax severs residual->classifier grads, while KL supplies exact classifier grads."""
    D = sim_data_cpu
    idx = torch.tensor(D.split.unlabeled[:32], dtype=torch.long)
    x_in = D.X[idx]
    x0 = D.ch0[idx]

    # Case 1: prior_kl == 0 -> classifier grads must be None or exact zero; regressor & backbone non-zero
    torch.manual_seed(0)
    m0 = MultitaskCNN(per_class_regression=True)
    m0.eval()  # deterministic BN statistics
    loss0, _ = hard_physics_loss(m0, x_in, x0, D, prior_kl=0.0)
    assert torch.isfinite(loss0)
    loss0.backward()
    for p in m0.classifier.parameters():
        assert p.grad is None or bool(torch.all(p.grad == 0))
    reg_grad_norm = sum(float(p.grad.abs().sum()) for p in m0.regressor.parameters() if p.grad is not None)
    bb_grad_norm = sum(float(p.grad.abs().sum()) for p in m0.backbone.parameters() if p.grad is not None)
    assert reg_grad_norm > 0.0
    assert bb_grad_norm > 0.0

    # Case 2: fixed skewed-class-distribution batch + prior_kl = 0.1 -> classifier grads equal KL-only grads
    torch.manual_seed(1)
    m_full = MultitaskCNN(per_class_regression=True)
    # Bias final classifier logits strongly toward class 0 so mean predicted distribution is skewed
    with torch.no_grad():
        m_full.classifier[-1].bias.copy_(torch.tensor([3.0, -1.0, -1.0, -1.0, -1.0]))
    m_kl = MultitaskCNN(per_class_regression=True)
    m_kl.load_state_dict(m_full.state_dict())
    m_full.eval()
    m_kl.eval()

    loss_full, info = hard_physics_loss(m_full, x_in, x0, D, prior_kl=0.1)
    assert float(info["kl"]) > 1e-4, "expected skewed batch distribution for KL gradient test"
    loss_full.backward()

    logits_kl, _ = m_kl(x_in)
    pm = torch.softmax(logits_kl, 1).mean(0)
    kl_only = 0.1 * (pm * (torch.log(pm.clamp_min(1e-12)) + math.log(5))).sum()
    kl_only.backward()

    clf_grad_total = 0.0
    for p_f, p_k in zip(m_full.classifier.parameters(), m_kl.classifier.parameters()):
        assert p_f.grad is not None and p_k.grad is not None
        clf_grad_total += float(p_f.grad.abs().sum())
        assert torch.allclose(p_f.grad, p_k.grad, atol=1e-5, rtol=1e-4)
    assert clf_grad_total > 0.0


def test_labeled_epr_uses_only_train_pool(sim_data_cpu):
    """Fill unlabeled pool with NaN to prove pinn_lab_epr reads ONLY split.train (even when batch_u > len(train))."""
    D = sim_data_cpu
    assert len(D.split.train) == 55 < 128
    # Poison unlabeled entries on a shallow copy so any access triggers FloatingPointError / NaN
    X_poison = D.X.clone()
    ch0_poison = D.ch0.clone()
    un_t = torch.tensor(D.split.unlabeled, dtype=torch.long)
    X_poison[un_t] = float("nan")
    ch0_poison[un_t] = float("nan")
    D_poison = replace(D, X=X_poison, ch0=ch0_poison)

    cfg = SimCfg(
        arm="pinn_lab_epr",
        percent=0.25,
        seed=0,
        steps=4,
        batch_l=16,
        batch_u=128,
        warmup_frac=0.0,
        ramp_frac=0.25,
        eval_every=4,
        device="cpu",
    )
    _, res, hist = train_sim(cfg, D_poison, log=lambda _: None)
    assert len(hist) == 1
    assert math.isfinite(float(hist["unl"].iloc[-1])) and float(hist["unl"].iloc[-1]) > 0.0
    assert math.isfinite(float(res["test_clean"]["acc"]))


def test_labeled_eq7_vs_legacy_offset_invariance(sim_data_cpu):
    """Eq. (7) labeled residual is 0 at truth and invariant to additive offset, unlike legacy log1p."""
    D = sim_data_cpu
    idx = torch.tensor(D.split.train[:32], dtype=torch.long)
    y_cls = D.y_cls[idx]
    x0 = D.ch0[idx]
    reg_oracle = D.y_norm[idx][:, None].expand(len(idx), 5, 3).clone()

    eq7_clean = float(labeled_eq7_physics_loss(reg_oracle, y_cls, x0, D))
    leg_clean = float(legacy_physics_loss(reg_oracle, y_cls, x0, D))
    assert eq7_clean < 1e-6
    assert leg_clean < 1e-6

    # Shift x0 by a constant additive offset: Eq. (7) must remain ~0, legacy must increase
    offset = 0.05
    eq7_off = float(labeled_eq7_physics_loss(reg_oracle, y_cls, x0 + offset, D))
    leg_off = float(legacy_physics_loss(reg_oracle, y_cls, x0 + offset, D))
    assert eq7_off < 1e-5
    assert leg_off > 0.1


def test_atomic_resume_logic(tmp_path):
    """Verify strict resume checks (all 3 files, valid JSON, matching config) and atomic publishing."""
    rs = _load_run_sim_module()
    cfg = SimCfg(arm="pinn_hard", percent=0.25, seed=1, steps=12000, device="cpu")
    out = str(tmp_path / "pinn_hard_p0.25_s1")

    ok, reason = rs.is_run_complete(out, cfg)
    assert not ok and "missing_or_empty" in reason

    model = MultitaskCNN(per_class_regression=True)
    hist = pd.DataFrame([{"step": 1, "sup": 1.0, "unl": 0.1}])
    res = {
        "cfg": {
            "arm": "pinn_hard", "percent": 0.25, "seed": 1, "split_seed": 42, "steps": 12000,
            "batch_l": 32, "batch_u": 128, "lr": 1e-3, "weight_decay": 1e-4, "warmup_frac": 0.15,
            "ramp_frac": 0.15, "alpha": 1.0, "prior_kl": 0.1, "pseudo_tau": 0.95, "aug": True,
            "surrogate": "exact", "phys_aug": False, "noise_rel": 0.02, "shift_px": 1.0,
            "gain_jitter": 0.05, "device": "cpu", "eval_every": 1000,
        },
        "test_clean": {"acc": 0.8},
        "test_noisy": {"acc": 0.7},
        "real_zero_shot": {"crack_acc_5k": 0.3},
        "scalers": {"x": {}, "y": {}},
    }
    rs.save_run_atomic(out, hist, model, res)

    ok, reason = rs.is_run_complete(out, cfg)
    assert ok and reason == "ok"

    # Config mismatch must fail
    ok_mis, reason_mis = rs.is_run_complete(out, SimCfg(arm="pinn_hard", percent=0.25, seed=1, steps=6000, device="cpu"))
    assert not ok_mis and "cfg_mismatch:steps" in reason_mis

    # Missing model.pt must fail
    os.remove(os.path.join(out, "model.pt"))
    ok_miss, reason_miss = rs.is_run_complete(out, cfg)
    assert not ok_miss and "missing_or_empty:model.pt" in reason_miss

    # Corrupt JSON must fail
    rs.save_run_atomic(out, hist, model, res)
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as f:
        f.write("{truncated")
    ok_bad, reason_bad = rs.is_run_complete(out, cfg)
    assert not ok_bad and "corrupt_result_json" in reason_bad


def test_template_search_two_layer_verification():
    """Verify exact 2-layer match with real_physics_check.json (9/10) and unoptimized reference loop."""
    if not os.path.isfile(paths.sim_path(5, 1)) or not os.path.isfile(paths.real_path()):
        pytest.skip("sim_5k_v1.npz or real_v2.npz missing")
    ref_json = _find_reference_json()
    if ref_json is None:
        pytest.skip("real_physics_check.json not found")
    sim = load_sim(paths.sim_path(5, 1))
    real = load_real(paths.real_path())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rep = verify_template_equivalence(sim, real, ref_json, dev)
    assert rep["passed"] is True
    assert abs(rep["summary_precomputed_l0"]["crack_acc"] - 0.9) < 1e-12
    assert rep["max_abs_full_resid_diff"] < 1e-6
    assert rep["max_abs_class_resid_diff"] < 1e-6


def test_short_smoke_new_arms(sim_data_cpu, tmp_path):
    """Short 4-step smoke run for all 4 new arms + atomic save/resume verification."""
    rs = _load_run_sim_module()
    D = sim_data_cpu
    for arm in ("pinn_hard", "pinn_aug_hard", "pinn_lab_epr", "pinn_lab_eq7"):
        cfg = SimCfg(
            arm=arm,
            percent=0.25,
            seed=0,
            steps=4,
            batch_l=16,
            batch_u=32,
            warmup_frac=0.0,
            ramp_frac=0.25,
            eval_every=4,
            device="cpu",
        )
        model, res, hist = train_sim(cfg, D, log=lambda _: None)
        out = str(tmp_path / f"{arm}_p0.25_s0")
        rs.save_run_atomic(out, hist, model, res)
        ok, reason = rs.is_run_complete(out, cfg)
        assert ok, f"{arm} failed resume check: {reason}"
        assert math.isfinite(float(res["test_clean"]["acc"]))


def test_run_registry_interrupted_rerun_and_tf32_mismatch(tmp_path):
    """Verify invalidation on interrupted rerun and strict TF32/code provenance enforcement."""
    from pfl.eval.run_registry import current_provenance, invalidate_run_completion, save_run_atomic, validate_sim_run

    cfg = SimCfg(arm="pinn_hard", percent=0.25, seed=0, steps=12000, device="cpu")
    out = str(tmp_path / "pinn_hard_p0.25_s0")
    model = MultitaskCNN(per_class_regression=True)
    hist = pd.DataFrame([{"step": 1, "sup": 1.0, "unl": 0.1}])
    prov_strict = {
        "sim_sha256": "abc", "real_sha256": "def", "code_sha256": "ghi",
        "tf32_matmul_allowed": False, "tf32_cudnn_allowed": False,
    }
    res = {
        "cfg": {
            "arm": "pinn_hard", "percent": 0.25, "seed": 0, "split_seed": 42, "steps": 12000,
            "batch_l": 32, "batch_u": 128, "lr": 1e-3, "weight_decay": 1e-4, "warmup_frac": 0.15,
            "ramp_frac": 0.15, "alpha": 1.0, "prior_kl": 0.1, "pseudo_tau": 0.95, "aug": True,
            "surrogate": "exact", "phys_aug": False, "noise_rel": 0.02, "shift_px": 1.0,
            "gain_jitter": 0.05, "device": "cpu", "eval_every": 1000,
        },
        "test_clean": {"acc": 0.8}, "test_noisy": {"acc": 0.7}, "real_zero_shot": {"crack_acc_5k": 0.3},
        "scalers": {"x": {}, "y": {}},
    }
    save_run_atomic(out, hist, model, res, provenance=prov_strict)
    ok, reason, _ = validate_sim_run(out, cfg, expected_provenance=prov_strict)
    assert ok and reason == "ok"

    # TF32 mismatch must be rejected
    prov_tf32 = dict(prov_strict, tf32_matmul_allowed=True)
    ok_tf, rsn_tf, _ = validate_sim_run(out, cfg, expected_provenance=prov_tf32)
    assert not ok_tf and "provenance_mismatch:tf32_matmul_allowed" in rsn_tf

    # Simulate rerun invalidated right before model overwrite, then interrupted before publishing result.json
    invalidate_run_completion(out)
    ok_int, rsn_int, _ = validate_sim_run(out, cfg, expected_provenance=prov_strict)
    assert not ok_int and "missing_or_empty:result.json" in rsn_int


def test_tn5_fold_threshold_no_leakage_from_heldout_label():
    """Perturbing held-out crack c's geometry label must NOT change g0[c] or tau_fold[c]."""
    if not os.path.isfile(paths.sim_path(5, 1)) or not os.path.isfile(paths.real_path()):
        pytest.skip("sim_5k_v1.npz or real_v2.npz missing")
    hyb_mod = _load_script_module("eval_hybrid.py", "eval_hyb_mod")
    from pfl.eval.template_search import compute_loco_gains_reference, load_base_library
    from pfl.physics.measurement import valid_mask

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = load_sim(paths.sim_path(5, 1))
    real = load_real(paths.real_path())
    sel = real.freq == 5000.0
    maps = torch.tensor(real.maps[sel], dtype=torch.float32, device=dev)
    cid, scls, swld = real.crack_id[sel], real.shape_idx[sel].copy(), real.wld[sel].copy()
    mask = valid_mask(device=dev)
    glib = load_base_library(sim, mask, dev)
    clib = hyb_mod.build_cube_library(sim, mask, dev)

    target_crack = 1
    g0_orig, _, _ = compute_loco_gains_reference(maps, glib.lib, glib.shape_idx, glib.wld, cid, scls, swld, mask)
    tr_orig = hyb_mod.compute_leak_free_fold_train_residuals(maps, cid, g0_orig, clib, mask)
    tau_orig = hyb_mod.tau_for_fold(tr_orig, target_crack, 0.95)

    # Perturb ONLY held-out crack 1's geometry & class labels drastically
    scls_pert = scls.copy()
    swld_pert = swld.copy()
    mask_c1 = cid == target_crack
    scls_pert[mask_c1] = (scls_pert[mask_c1] + 2) % 5
    swld_pert[mask_c1] = np.array([1.4, 18.0, 2.9])

    g0_pert, _, _ = compute_loco_gains_reference(maps, glib.lib, glib.shape_idx, glib.wld, cid, scls_pert, swld_pert, mask)
    tr_pert = hyb_mod.compute_leak_free_fold_train_residuals(maps, cid, g0_pert, clib, mask)
    tau_pert = hyb_mod.tau_for_fold(tr_pert, target_crack, 0.95)

    i_c1 = int(np.where(mask_c1)[0][0])
    assert g0_orig[i_c1] == g0_pert[i_c1], "g0 for held-out crack changed when held-out label changed!"
    assert tau_orig == tau_pert, "tau_fold for held-out crack leaked held-out label!"


def test_full_100pct_dipole_split_and_smoke():
    """Verify percent=100 gives 23,148 train / 0 unlabeled and runs cleanly for sup & pinn_lab_eq7."""
    if not os.path.isfile(paths.sim_path(5, 1)):
        pytest.skip("sim_5k_v1.npz missing")
    D100 = load_sim_data(SimCfg(percent=100.0), torch.device("cpu"))
    assert len(D100.split.train) == 23148
    assert len(D100.split.unlabeled) == 0
    for arm in ("sup", "pinn_lab_eq7"):
        cfg = SimCfg(arm=arm, percent=100.0, seed=0, steps=2, batch_l=16, warmup_frac=0.0, ramp_frac=0.5, eval_every=2, device="cpu")
        _, res, _ = train_sim(cfg, D100, log=lambda _: None)
        assert res["n_labels"] == 23148 and res["n_unlabeled"] == 0
        assert math.isfinite(float(res["test_clean"]["acc"]))


def test_pack_sha256_detects_stale_version_and_byte_corruption(tmp_path):
    """Pack verifier must detect stale extracted folder vs new ZIP and 1-byte same-size corruption."""
    import zipfile
    from pfl.eval.pipeline_gates import compute_pack_sha256, read_zip_pack_sha256, verify_pack_dir
    from pfl.eval.run_registry import sha256_file

    def _make_pack(root: Path, payload: bytes) -> tuple[str, Path]:
        root.mkdir(parents=True, exist_ok=True)
        fp = root / "sample.bin"
        fp.write_bytes(payload)
        files = {"sample.bin": {"size_bytes": len(payload), "sha256": sha256_file(str(fp))}}
        psha = compute_pack_sha256(files)
        (root / "pack_manifest.json").write_text(json.dumps({"pack_sha256": psha, "files": files}), encoding="utf-8")
        return psha, fp

    old_dir = tmp_path / "extracted_old"
    old_sha, old_fp = _make_pack(old_dir, b"ABCD1234")
    ok, reason, got_sha = verify_pack_dir(str(old_dir), expected_pack_sha256=old_sha)
    assert ok and reason == "ok" and got_sha == old_sha

    # New ZIP with same file size but updated content -> new pack_sha256
    new_dir = tmp_path / "new_src"
    new_sha, _ = _make_pack(new_dir, b"WXYZ1234")
    zip_p = tmp_path / "colab_pack.zip"
    with zipfile.ZipFile(zip_p, "w") as zf:
        for p in new_dir.rglob("*"):
            if p.is_file():
                zf.write(p, f"colab_pack/{p.relative_to(new_dir).as_posix()}")
    assert read_zip_pack_sha256(str(zip_p)) == new_sha

    # Extracted old dir MUST be rejected against new ZIP pack_sha256
    ok_stale, rsn_stale, _ = verify_pack_dir(str(old_dir), expected_pack_sha256=new_sha)
    assert not ok_stale and "pack_version_mismatch" in rsn_stale

    # Same-size 1-byte corruption inside extracted dir MUST be rejected by SHA-256
    old_fp.write_bytes(b"ABCD1235")
    ok_corrupt, rsn_corrupt, _ = verify_pack_dir(str(old_dir), expected_pack_sha256=old_sha)
    assert not ok_corrupt and "sha256_mismatch" in rsn_corrupt


def test_tn1_and_tn5_strict_skip_gates(tmp_path):
    """TN1/TN5 skip gates must reject skip on env_id, pack_sha256, config, or checkpoint SHA-256 mismatch."""
    from pfl.eval.pipeline_gates import check_tn1_completed, check_tn5_completed
    from pfl.eval.run_registry import sha256_file

    sim_f = tmp_path / "sim.npz"
    real_f = tmp_path / "real.npz"
    ref_f = tmp_path / "ref.json"
    ck1 = tmp_path / "ck1.pt"
    ck2 = tmp_path / "ck2.pt"
    for p, b in ((sim_f, b"sim"), (real_f, b"real"), (ref_f, b"{}"), (ck1, b"ckpt1"), (ck2, b"ckpt2")):
        p.write_bytes(b)

    pack_sha = "a" * 64
    env_id = "Tesla T4|torch=2.5.1|cuda=12.1"

    # TN1 valid
    d1 = tmp_path / "tn1"
    d1.mkdir()
    cfg1 = {"devices": ["cuda", "cpu"], "gpu_runs": 100, "physics_ft_folds": 10}
    (d1 / "latency.csv").write_text("device,method\ncuda,cnn\n", encoding="utf-8")
    (d1 / "latency_raw.json").write_text("{}", encoding="utf-8")
    (d1 / "template_verification.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
    m1 = {
        "status": "completed", "verification_passed": True,
        "tf32_matmul_allowed": False, "tf32_cudnn_allowed": False,
        "pack_sha256": pack_sha, "env_id": env_id, "config": cfg1,
        "inputs": {
            "sim_5k_v1": {"sha256": sha256_file(str(sim_f))},
            "real_v2": {"sha256": sha256_file(str(real_f))},
            "checkpoint": {"sha256": sha256_file(str(ck1))},
            "reference_json": {"sha256": sha256_file(str(ref_f))},
        },
    }
    (d1 / "manifest.json").write_text(json.dumps(m1), encoding="utf-8")
    assert check_tn1_completed(str(d1), cfg1, env_id, pack_sha, str(ck1), str(sim_f), str(real_f), str(ref_f))[0]
    assert not check_tn1_completed(str(d1), cfg1, "NVIDIA L4|torch=2.5.1|cuda=12.1", pack_sha, str(ck1), str(sim_f), str(real_f), str(ref_f))[0]
    assert not check_tn1_completed(str(d1), {**cfg1, "gpu_runs": 50}, env_id, pack_sha, str(ck1), str(sim_f), str(real_f), str(ref_f))[0]
    assert not check_tn1_completed(str(d1), cfg1, env_id, "b" * 64, str(ck1), str(sim_f), str(real_f), str(ref_f))[0]
    assert not check_tn1_completed(str(d1), cfg1, env_id, pack_sha, str(ck2), str(sim_f), str(real_f), str(ref_f))[0]

    # TN5 valid
    d5 = tmp_path / "tn5"
    d5.mkdir()
    cfg5 = {"prespecified_radii": [2, 2, 3], "prespecified_q": 0.95, "sim_test_n": 300}
    (d5 / "hybrid_summary.csv").write_text("domain\nreal_5k_loco\n", encoding="utf-8")
    (d5 / "hybrid_predictions.csv").write_text("scan_idx\n0\n", encoding="utf-8")
    (d5 / "ft_sup_preds.npz").write_bytes(b"npz")
    m5 = {
        "status": "completed", "tf32_matmul_allowed": False, "tf32_cudnn_allowed": False,
        "pack_sha256": pack_sha, "env_id": env_id, "config": cfg5,
        "inputs": {
            "sim_5k_v1": {"sha256": sha256_file(str(sim_f))},
            "real_v2": {"sha256": sha256_file(str(real_f))},
            "reference_json": {"sha256": sha256_file(str(ref_f))},
            "checkpoints": [{"sha256": sha256_file(str(ck1))}, {"sha256": sha256_file(str(ck2))}],
        },
    }
    (d5 / "manifest.json").write_text(json.dumps(m5), encoding="utf-8")
    assert check_tn5_completed(str(d5), cfg5, env_id, pack_sha, [str(ck1), str(ck2)], str(sim_f), str(real_f), str(ref_f))[0]
    assert not check_tn5_completed(str(d5), cfg5, env_id, pack_sha, [str(ck1)], str(sim_f), str(real_f), str(ref_f))[0]
    assert not check_tn5_completed(str(d5), {**cfg5, "sim_test_n": 100}, env_id, pack_sha, [str(ck1), str(ck2)], str(sim_f), str(real_f), str(ref_f))[0]


def test_ablation_env_lock_and_mixed_env_rejection(tmp_path):
    """env_lock must block mixing GPUs in the same study; summarize_ablation must not pair across env_ids."""
    import subprocess
    import pandas as pd
    from pfl.eval.run_registry import current_provenance, load_or_lock_study_env, save_run_atomic
    from pfl.models.cnn import MultitaskCNN

    study_dir = tmp_path / "mixed_study"
    prov_t4 = current_provenance(strict_fp32=True)
    prov_t4.update({"gpu_name": "Tesla T4", "env_id": f"Tesla T4|torch={prov_t4['torch_version']}|cuda={prov_t4['cuda_version'] or 'none'}", "tf32_matmul_allowed": False, "tf32_cudnn_allowed": False})
    prov_l4 = dict(prov_t4)
    prov_l4.update({"gpu_name": "NVIDIA L4", "env_id": f"NVIDIA L4|torch={prov_t4['torch_version']}|cuda={prov_t4['cuda_version'] or 'none'}"})

    # Lock study to T4 -> L4 must raise RuntimeError
    load_or_lock_study_env(str(study_dir), prov_t4, allow_mixed_env=False)
    with pytest.raises(RuntimeError, match="locked to environment"):
        load_or_lock_study_env(str(study_dir), prov_l4, allow_mixed_env=False)

    # Remove env_lock and write 1 run from T4 (`pinn`) + 1 run from L4 (`pinn_hard`) at same percent/seed
    (study_dir / "env_lock.json").unlink()
    m = MultitaskCNN(per_class_regression=True)
    hist = pd.DataFrame([{"step": 1, "loss": 1.0}])
    for arm, prov in (("pinn", prov_t4), ("pinn_hard", prov_l4)):
        cfg = SimCfg(arm=arm, percent=1.0, seed=0, steps=10, device="cpu")
        res = {
            "cfg": vars(cfg), "n_labels": 230, "n_unlabeled": 22918, "train_time_s": 1.0, "scalers": {},
            "test_clean": {"acc": 0.9, "mae_W": 0.1, "mae_L": 0.2, "mae_D": 0.1},
            "test_noisy": {"acc": 0.85, "mae_W": 0.12, "mae_L": 0.22, "mae_D": 0.12},
            "real_zero_shot": {"crack_acc_5k": 0.4, "mae_W_5k": 0.3, "mae_D_5k": 0.3},
        }
        save_run_atomic(str(study_dir / f"{arm}_p1_s0"), hist, m, res, provenance=prov)

    repo_root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "summarize_ablation.py"),
         "--in-dir", str(study_dir), "--expected-steps", "10", "--require-strict-fp32"],
        env=env, capture_output=True, text=True, check=True,
    )
    man = json.loads((study_dir / "manifest.json").read_text(encoding="utf-8"))
    assert man["single_env_ok"] is False
    assert man["status"] == "mixed_env_error"
    assert man["core_33_complete"] is False
    # Paired delta CSV must NOT pair T4 pinn against L4 pinn_hard!
    delta_txt = (study_dir / "ablation_paired_deltas.csv").read_text(encoding="utf-8").strip()
    assert delta_txt == "" or len(delta_txt.splitlines()) <= 1


def test_final_audit_zip_gating_and_sim_hybrid_paired_columns(tmp_path):
    """audit_and_package_results must gate results_for_paper.zip; sim hybrid must time full & hybrid on equal scan counts."""
    from pfl.eval.pipeline_gates import audit_and_package_results

    out_root = tmp_path / "outputs"
    runs_root = out_root / "runs"
    runs_root.mkdir(parents=True)
    pack_sha = "c" * 64

    # Incomplete state -> MUST write results_PARTIAL_INCOMPLETE.zip and NOT results_for_paper.zip
    (runs_root / "supplemental_checks").mkdir()
    (runs_root / "supplemental_checks" / "preflight_tests.json").write_text(
        json.dumps({"passed": True, "pack_sha256": pack_sha, "env_id": "T4"}), encoding="utf-8"
    )
    s_part = audit_and_package_results(runs_root, expected_pack_sha256=pack_sha)
    assert s_part["all_required_passed"] is False
    assert (out_root / "results_PARTIAL_INCOMPLETE.zip").is_file()
    assert not (out_root / "results_for_paper.zip").is_file()

    # Complete all 4 required gates -> MUST write results_for_paper.zip and remove partial zip
    for sub, payload in (
        ("supplemental_latency", {"status": "completed", "verification_passed": True, "tf32_matmul_allowed": False, "pack_sha256": pack_sha, "env_id": "T4"}),
        ("supplemental_hybrid", {"status": "completed", "tf32_matmul_allowed": False, "pack_sha256": pack_sha, "env_id": "T4"}),
        ("supplemental_ablation", {"status": "completed", "core_33_complete": True, "single_env_ok": True, "duplicate_keys": [], "unique_env_ids": ["T4"], "n_valid_runs": 33, "missing_core_33_runs": []}),
    ):
        d = runs_root / sub
        d.mkdir(exist_ok=True)
        (d / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    s_ok = audit_and_package_results(runs_root, expected_pack_sha256=pack_sha)
    assert s_ok["all_required_passed"] is True
    assert (out_root / "results_for_paper.zip").is_file()
    assert not (out_root / "results_PARTIAL_INCOMPLETE.zip").is_file()

    # Paired sim hybrid timing & explicit scan_acc column check (10 stratified maps = 2/shape)
    if os.path.isfile(paths.sim_path(5, 1)):
        hyb_mod = _load_script_module("eval_hybrid.py", "eval_hyb_sim_mod")
        from pfl.physics.measurement import valid_mask
        from pfl.models.cnn import MultitaskCNN
        from pfl.data.features import ChannelScaler

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sim = load_sim(paths.sim_path(5, 1))
        D = load_sim_data(SimCfg(percent=1.0, seed=0, device=str(dev)), dev, sim=sim)
        mask = valid_mask(device=dev)
        clib = hyb_mod.build_cube_library(sim, mask, dev)

        ckpt_p = tmp_path / "dummy_ckpt.pt"
        m = MultitaskCNN(per_class_regression=True)
        xs = ChannelScaler(mean=np.zeros(2), std=np.ones(2))
        torch.save({"state": m.state_dict(), "cfg": {"arm": "sup", "percent": 1.0, "seed": 0}, "scalers": {"x": xs.state()}}, ckpt_p)

        sim_rows, sel_idx = hyb_mod.evaluate_sim_hybrid([str(ckpt_p)], D, clib, mask, (1, 1, 1), n_total=10, dev=dev)
        assert len(sel_idx) == 10
        assert len(sim_rows) == 4  # full + hybrid for both sim_test_clean and sim_test_noisy
        for row in sim_rows:
            assert row["n_scans_timed"] == 10, f"Full & hybrid must time the exact same 10 scans: {row}"
            assert math.isnan(row["crack_acc"]), "Simulated single-scan rows must NOT overload crack_acc"
            assert 0.0 <= row["scan_acc"] <= 1.0
            assert math.isfinite(row["speedup_median"]) and row["speedup_median"] > 0.0

