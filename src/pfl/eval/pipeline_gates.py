"""Strict pack verification, stage skip-gates (TN1/TN5), and final audit ZIP gating for Colab pipelines."""

from __future__ import annotations

import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

from .run_registry import sha256_file


def compute_pack_sha256(file_hashes: dict[str, dict]) -> str:
    """Deterministic SHA-256 over sorted (rel_path, size_bytes, sha256) entries of a pack manifest."""
    canonical = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def read_zip_pack_sha256(zip_path: str) -> str | None:
    """Read pack_sha256 from colab_pack/pack_manifest.json inside a ZIP without extracting."""
    if not os.path.isfile(zip_path):
        return None
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open("colab_pack/pack_manifest.json") as f:
                man = json.load(f)
        files = man.get("files")
        declared = man.get("pack_sha256")
        if not isinstance(files, dict) or not declared:
            return None
        if compute_pack_sha256(files) != declared:
            return None
        return str(declared)
    except Exception:
        return None


def verify_pack_dir(pack_dir: str, expected_pack_sha256: str | None = None) -> tuple[bool, str, str | None]:
    """Verify full SHA-256 integrity of every file in an extracted colab_pack directory."""
    man_p = os.path.join(pack_dir, "pack_manifest.json")
    if not os.path.isfile(man_p):
        return False, "missing_pack_manifest", None
    try:
        with open(man_p, encoding="utf-8") as f:
            man = json.load(f)
    except Exception as exc:
        return False, f"corrupt_pack_manifest:{exc}", None

    files = man.get("files")
    declared = man.get("pack_sha256")
    if not isinstance(files, dict) or not declared:
        return False, "manifest_missing_pack_sha256", None
    recomputed = compute_pack_sha256(files)
    if recomputed != declared:
        return False, f"manifest_internal_hash_mismatch:{declared[:12]}!={recomputed[:12]}", None
    if expected_pack_sha256 is not None and declared != expected_pack_sha256:
        return False, f"pack_version_mismatch:dir={declared[:12]}!=zip={expected_pack_sha256[:12]}", declared

    for rel, info in files.items():
        fp = os.path.join(pack_dir, rel)
        if not os.path.isfile(fp):
            return False, f"missing_file:{rel}", declared
        if os.path.getsize(fp) != info.get("size_bytes"):
            return False, f"size_mismatch:{rel}", declared
        if sha256_file(fp) != info.get("sha256"):
            return False, f"sha256_mismatch:{rel}", declared

    return True, "ok", declared


def check_tn1_completed(
    out_dir: str,
    expected_cfg: dict,
    expected_env_id: str,
    expected_pack_sha256: str | None,
    checkpoint_path: str,
    sim_path: str,
    real_path: str,
    reference_json_path: str,
) -> tuple[bool, str]:
    """Strict skip gate for TN1 latency benchmark."""
    req_files = ("manifest.json", "template_verification.json", "latency.csv", "latency_raw.json")
    for fname in req_files:
        p = os.path.join(out_dir, fname)
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            return False, f"missing_or_empty:{fname}"
    try:
        with open(os.path.join(out_dir, "manifest.json"), encoding="utf-8") as f:
            m = json.load(f)
        with open(os.path.join(out_dir, "template_verification.json"), encoding="utf-8") as f:
            v = json.load(f)
    except Exception as exc:
        return False, f"corrupt_json:{exc}"

    if m.get("status") != "completed":
        return False, f"status_not_completed:{m.get('status')}"
    if v.get("passed") is not True or m.get("verification_passed") is not True:
        return False, "template_verification_not_passed"
    if m.get("tf32_matmul_allowed") is not False or m.get("tf32_cudnn_allowed") is not False:
        return False, "tf32_not_disabled"
    if expected_pack_sha256 is not None and m.get("pack_sha256") != expected_pack_sha256:
        return False, f"pack_sha256_mismatch:got={m.get('pack_sha256')},exp={expected_pack_sha256}"
    if m.get("env_id") != expected_env_id:
        return False, f"env_id_mismatch:got={m.get('env_id')},exp={expected_env_id}"
    if m.get("config") != expected_cfg:
        return False, f"config_mismatch:got={m.get('config')},exp={expected_cfg}"

    inputs = m.get("inputs", {})
    for key, fpath in (
        ("sim_5k_v1", sim_path),
        ("real_v2", real_path),
        ("checkpoint", checkpoint_path),
        ("reference_json", reference_json_path),
    ):
        exp_h = sha256_file(fpath)
        got_h = (inputs.get(key) or {}).get("sha256")
        if exp_h is None or got_h != exp_h:
            return False, f"input_sha256_mismatch:{key}"
    return True, "ok"


def check_tn5_completed(
    out_dir: str,
    expected_cfg: dict,
    expected_env_id: str,
    expected_pack_sha256: str | None,
    checkpoint_paths: list[str],
    sim_path: str,
    real_path: str,
    reference_json_path: str,
) -> tuple[bool, str]:
    """Strict skip gate for TN5 hybrid evaluation."""
    req_files = ("manifest.json", "hybrid_summary.csv", "hybrid_predictions.csv", "ft_sup_preds.npz")
    for fname in req_files:
        p = os.path.join(out_dir, fname)
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            return False, f"missing_or_empty:{fname}"
    try:
        with open(os.path.join(out_dir, "manifest.json"), encoding="utf-8") as f:
            m = json.load(f)
    except Exception as exc:
        return False, f"corrupt_manifest:{exc}"

    if m.get("status") != "completed":
        return False, f"status_not_completed:{m.get('status')}"
    if m.get("tf32_matmul_allowed") is not False or m.get("tf32_cudnn_allowed") is not False:
        return False, "tf32_not_disabled"
    if expected_pack_sha256 is not None and m.get("pack_sha256") != expected_pack_sha256:
        return False, f"pack_sha256_mismatch:got={m.get('pack_sha256')},exp={expected_pack_sha256}"
    if m.get("env_id") != expected_env_id:
        return False, f"env_id_mismatch:got={m.get('env_id')},exp={expected_env_id}"
    if m.get("config") != expected_cfg:
        return False, f"config_mismatch:got={m.get('config')},exp={expected_cfg}"

    inputs = m.get("inputs", {})
    for key, fpath in (("sim_5k_v1", sim_path), ("real_v2", real_path), ("reference_json", reference_json_path)):
        exp_h = sha256_file(fpath)
        got_h = (inputs.get(key) or {}).get("sha256")
        if exp_h is None or got_h != exp_h:
            return False, f"input_sha256_mismatch:{key}"

    got_ckpts = [c.get("sha256") for c in inputs.get("checkpoints", [])]
    exp_ckpts = [sha256_file(p) for p in checkpoint_paths]
    if any(h is None for h in exp_ckpts) or got_ckpts != exp_ckpts:
        return False, "checkpoint_list_sha256_mismatch"

    return True, "ok"


def audit_and_package_results(
    runs_root: str | Path,
    expected_pack_sha256: str | None = None,
) -> dict:
    """Audit all required stages and export `results_for_paper.zip` ONLY when all required gates pass.

    If any required stage is missing, partial, failed, or mixed-env, writes `results_PARTIAL_INCOMPLETE.zip`
    instead and removes any stale `results_for_paper.zip` so partial outputs cannot be mistaken for final results.
    """
    runs_root = Path(runs_root)
    summary: dict = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "expected_pack_sha256": expected_pack_sha256,
        "stages": {},
        "stage_details": {},
        "blocking_reasons": [],
    }

    def _read(path: Path) -> dict | None:
        if not path.is_file():
            return None
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    # 1. Pre-flight
    pf = _read(runs_root / "supplemental_checks" / "preflight_tests.json")
    if pf is None:
        summary["stages"]["preflight"] = "missing"
        summary["blocking_reasons"].append("preflight:missing")
    else:
        ok = bool(pf.get("passed") is True)
        if expected_pack_sha256 and pf.get("pack_sha256") != expected_pack_sha256:
            ok = False
            summary["blocking_reasons"].append("preflight:pack_sha256_mismatch")
        elif not ok:
            summary["blocking_reasons"].append("preflight:failed")
        summary["stages"]["preflight"] = "passed" if ok else "failed"
        summary["stage_details"]["preflight"] = {"pack_sha256": pf.get("pack_sha256"), "env_id": pf.get("env_id")}

    # 2. TN1 Latency
    tn1 = _read(runs_root / "supplemental_latency" / "manifest.json")
    if tn1 is None:
        summary["stages"]["tn1_latency"] = "missing"
        summary["blocking_reasons"].append("tn1_latency:missing")
    else:
        st = tn1.get("status", "unknown")
        ok = (st == "completed") and (tn1.get("verification_passed") is True) and (tn1.get("tf32_matmul_allowed") is False)
        if expected_pack_sha256 and tn1.get("pack_sha256") != expected_pack_sha256:
            ok = False
            summary["blocking_reasons"].append("tn1_latency:pack_sha256_mismatch")
        elif not ok:
            summary["blocking_reasons"].append(f"tn1_latency:{st}")
        summary["stages"]["tn1_latency"] = "completed" if ok else (st if st != "completed" else "failed_gate")
        summary["stage_details"]["tn1_latency"] = {"pack_sha256": tn1.get("pack_sha256"), "env_id": tn1.get("env_id")}

    # 3. TN5 Hybrid
    tn5 = _read(runs_root / "supplemental_hybrid" / "manifest.json")
    if tn5 is None:
        summary["stages"]["tn5_hybrid"] = "missing"
        summary["blocking_reasons"].append("tn5_hybrid:missing")
    else:
        st = tn5.get("status", "unknown")
        ok = (st == "completed") and (tn5.get("tf32_matmul_allowed") is False)
        if expected_pack_sha256 and tn5.get("pack_sha256") != expected_pack_sha256:
            ok = False
            summary["blocking_reasons"].append("tn5_hybrid:pack_sha256_mismatch")
        elif not ok:
            summary["blocking_reasons"].append(f"tn5_hybrid:{st}")
        summary["stages"]["tn5_hybrid"] = "completed" if ok else (st if st != "completed" else "failed_gate")
        summary["stage_details"]["tn5_hybrid"] = {"pack_sha256": tn5.get("pack_sha256"), "env_id": tn5.get("env_id")}

    # 4. TN2 & TN3 + Full Dipole 100% Ablation (33 core runs, single env)
    ab = _read(runs_root / "supplemental_ablation" / "manifest.json")
    if ab is None:
        summary["stages"]["tn2_3_ablation_and_full100"] = "missing"
        summary["blocking_reasons"].append("tn2_3_ablation_and_full100:missing")
    else:
        st = ab.get("status", "unknown")
        ok = (
            (st == "completed")
            and (ab.get("core_33_complete") is True)
            and (ab.get("single_env_ok") is True)
            and (len(ab.get("duplicate_keys", [])) == 0)
        )
        if not ok:
            summary["blocking_reasons"].append(f"tn2_3_ablation_and_full100:{st}")
        summary["stages"]["tn2_3_ablation_and_full100"] = "completed" if ok else st
        summary["stage_details"]["tn2_3_ablation_and_full100"] = {
            "unique_env_ids": ab.get("unique_env_ids"),
            "n_valid_runs": ab.get("n_valid_runs"),
            "missing_core_33_runs": ab.get("missing_core_33_runs"),
        }

    # Optional 4D
    opt_hyb100 = _read(runs_root / "supplemental_hybrid_full100" / "manifest.json")
    summary["stages"]["optional_real_hybrid_full100"] = (
        opt_hyb100.get("status", "unknown") if opt_hyb100 is not None else "optional_not_run"
    )

    all_passed = len(summary["blocking_reasons"]) == 0
    summary["all_required_passed"] = all_passed

    official_zip = runs_root.parent / "results_for_paper.zip"
    partial_zip = runs_root.parent / "results_PARTIAL_INCOMPLETE.zip"
    target_zip = official_zip if all_passed else partial_zip
    stale_zip = partial_zip if all_passed else official_zip
    if stale_zip.is_file():
        stale_zip.unlink()

    summary["exported_zip"] = target_zip.name
    summary["status"] = "completed" if all_passed else "incomplete"

    final_man = runs_root / "FINAL_SUMMARY_MANIFEST.json"
    tmp_man = str(final_man) + ".tmp"
    with open(tmp_man, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_man, final_man)

    tmp_zip = str(target_zip) + ".tmp"
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(runs_root.rglob("*")):
            if not p.is_file() or p.suffix in (".pt", ".npz") or p.name.endswith(".tmp"):
                continue
            zf.write(p, p.relative_to(runs_root).as_posix())
    os.replace(tmp_zip, target_zip)
    summary["exported_zip_mb"] = round(target_zip.stat().st_size / (1024 ** 2), 3)
    return summary
