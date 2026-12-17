"""Shared run-completion validation, provenance fingerprinting, and atomic saving for TN2/TN3."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import torch

from .. import paths
from ..semisup import SimCfg

CFG_MATCH_KEYS = (
    "arm",
    "percent",
    "seed",
    "split_seed",
    "steps",
    "batch_l",
    "batch_u",
    "lr",
    "weight_decay",
    "warmup_frac",
    "ramp_frac",
    "alpha",
    "prior_kl",
    "pseudo_tau",
    "aug",
    "surrogate",
    "phys_aug",
    "noise_rel",
    "shift_px",
    "gain_jitter",
)

CORE_33_RUNS = (
    [(arm, p, s) for arm in ("sup", "pinn", "pinn_hard", "pinn_lab_epr") for p in (0.25, 1.0) for s in (0, 1, 2)]
    + [(arm, 1.0, s) for arm in ("pinn_legacy", "pinn_lab_eq7") for s in (0, 1, 2)]
    + [("sup", 100.0, s) for s in (0, 1, 2)]
)


def sha256_file(path: str) -> str | None:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_fingerprint() -> str:
    """Stable SHA-256 across core training/physics source files."""
    pkg = Path(__file__).resolve().parent.parent
    rel_files = (
        "semisup.py",
        "models/cnn.py",
        "losses/physics.py",
        "physics/library.py",
        "physics/forward.py",
        "data/features.py",
        "data/splits.py",
    )
    h = hashlib.sha256()
    for rel in rel_files:
        p = pkg / rel
        if p.is_file():
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def env_id_from_provenance(prov: dict | None) -> str:
    if not isinstance(prov, dict):
        return "unknown"
    gpu = prov.get("gpu_name") or "CPU"
    tv = prov.get("torch_version") or "unknown"
    cv = prov.get("cuda_version") or "none"
    return f"{gpu}|torch={tv}|cuda={cv}"


def current_provenance(strict_fp32: bool | None = None) -> dict:
    cuda_ok = torch.cuda.is_available()
    tf32_m = bool(torch.backends.cuda.matmul.allow_tf32) if cuda_ok else False
    tf32_c = bool(torch.backends.cudnn.allow_tf32) if cuda_ok else False
    prov = {
        "sim_sha256": sha256_file(paths.sim_path(5, 1)),
        "real_sha256": sha256_file(paths.real_path()),
        "code_sha256": code_fingerprint(),
        "pack_sha256": os.environ.get("PFL_PACK_SHA256"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
        "tf32_matmul_allowed": tf32_m,
        "tf32_cudnn_allowed": tf32_c,
        "strict_fp32_requested": bool(strict_fp32) if strict_fp32 is not None else (not tf32_m and not tf32_c),
    }
    prov["env_id"] = env_id_from_provenance(prov)
    return prov


def load_or_lock_study_env(study_dir: str, cur_prov: dict, allow_mixed_env: bool = False) -> dict:
    """Lock a study directory to a single GPU/PyTorch/CUDA environment to prevent mixed-GPU paired runs."""
    os.makedirs(study_dir, exist_ok=True)
    lock_path = os.path.join(study_dir, "env_lock.json")
    cur_env = {
        "env_id": cur_prov.get("env_id") or env_id_from_provenance(cur_prov),
        "gpu_name": cur_prov.get("gpu_name"),
        "torch_version": cur_prov.get("torch_version"),
        "cuda_version": cur_prov.get("cuda_version"),
        "tf32_matmul_allowed": cur_prov.get("tf32_matmul_allowed"),
        "tf32_cudnn_allowed": cur_prov.get("tf32_cudnn_allowed"),
        "sim_sha256": cur_prov.get("sim_sha256"),
        "real_sha256": cur_prov.get("real_sha256"),
        "code_sha256": cur_prov.get("code_sha256"),
        "pack_sha256": cur_prov.get("pack_sha256"),
    }
    if os.path.isfile(lock_path):
        with open(lock_path, encoding="utf-8") as f:
            locked = json.load(f)
        if not allow_mixed_env and locked.get("env_id") != cur_env["env_id"]:
            raise RuntimeError(
                f"Study '{study_dir}' is locked to environment [{locked.get('env_id')}], "
                f"but current session is [{cur_env['env_id']}]. "
                "Do not mix different GPUs/PyTorch/CUDA versions in the same paired ablation study "
                "(reconnect to the same GPU, use a new --study directory, or pass --allow-mixed-env)."
            )
        return locked
    tmp = lock_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cur_env, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, lock_path)
    return cur_env


def _cfg_values_equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) is bool(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def validate_sim_run(
    out_dir: str,
    expected_cfg: SimCfg | None = None,
    expected_provenance: dict | None = None,
    require_same_env: bool = True,
) -> tuple[bool, str, dict | None]:
    """Strict shared validator used by both `run_sim.py` (resume) and `summarize_ablation.py`.

    Checks:
      1. All three artifacts (`result.json`, `history.csv`, `model.pt`) exist and are non-empty.
      2. `result.json` parses cleanly and contains required metric/config sections.
      3. If `expected_cfg` is provided, every key in CFG_MATCH_KEYS matches exactly.
      4. If `expected_provenance` is provided, checks data hashes, code hash, TF32 flags,
         and (when `require_same_env=True`) GPU/PyTorch/CUDA environment identity.
    """
    for fname in ("result.json", "history.csv", "model.pt"):
        fpath = os.path.join(out_dir, fname)
        if not os.path.isfile(fpath) or os.path.getsize(fpath) == 0:
            return False, f"missing_or_empty:{fname}", None
    try:
        with open(os.path.join(out_dir, "result.json"), encoding="utf-8") as f:
            saved = json.load(f)
    except Exception as exc:
        return False, f"corrupt_result_json:{exc}", None
    if not isinstance(saved, dict):
        return False, "result_not_dict", None
    for req_key in ("cfg", "test_clean", "test_noisy", "real_zero_shot"):
        if req_key not in saved:
            return False, f"missing_key:{req_key}", None
    got_cfg = saved["cfg"]
    if not isinstance(got_cfg, dict):
        return False, "cfg_not_dict", None

    if expected_cfg is not None:
        exp = asdict(expected_cfg)
        for k in CFG_MATCH_KEYS:
            if k not in got_cfg or not _cfg_values_equal(got_cfg[k], exp[k]):
                return False, f"cfg_mismatch:{k}(got={got_cfg.get(k)!r},exp={exp[k]!r})", None

    if expected_provenance is not None:
        got_prov = saved.get("provenance")
        if not isinstance(got_prov, dict):
            return False, "missing_provenance", None
        check_keys = ["sim_sha256", "real_sha256", "code_sha256", "tf32_matmul_allowed", "tf32_cudnn_allowed"]
        for pk in check_keys:
            exp_v = expected_provenance.get(pk)
            if exp_v is not None and got_prov.get(pk) != exp_v:
                return False, f"provenance_mismatch:{pk}(got={got_prov.get(pk)!r},exp={exp_v!r})", None
        if require_same_env:
            exp_env = expected_provenance.get("env_id") or env_id_from_provenance(expected_provenance)
            got_env = got_prov.get("env_id") or env_id_from_provenance(got_prov)
            if exp_env != "unknown" and got_env != exp_env:
                return False, f"env_mismatch:(got={got_env!r},exp={exp_env!r})", None

    return True, "ok", saved


def invalidate_run_completion(out_dir: str) -> None:
    """Remove any stale completion marker (`result.json`) BEFORE writing new artifacts."""
    res_path = os.path.join(out_dir, "result.json")
    if os.path.exists(res_path):
        os.remove(res_path)


def save_run_atomic(out_dir: str, hist, model, res: dict, provenance: dict | None = None) -> None:
    """Invalidate stale completion marker, write history + model, then publish result.json LAST."""
    os.makedirs(out_dir, exist_ok=True)
    invalidate_run_completion(out_dir)
    payload = dict(res)
    if provenance is not None:
        payload["provenance"] = provenance

    hist_tmp = os.path.join(out_dir, "history.csv.tmp")
    model_tmp = os.path.join(out_dir, "model.pt.tmp")
    res_tmp = os.path.join(out_dir, "result.json.tmp")

    hist.to_csv(hist_tmp, index=False)
    os.replace(hist_tmp, os.path.join(out_dir, "history.csv"))

    torch.save({"state": model.state_dict(), "cfg": payload["cfg"], "scalers": payload["scalers"]}, model_tmp)
    os.replace(model_tmp, os.path.join(out_dir, "model.pt"))

    with open(res_tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(res_tmp, os.path.join(out_dir, "result.json"))
