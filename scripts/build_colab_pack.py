"""Build self-contained `colab_pack/` and `colab_pack.zip` (~115 MB) for TN1, TN2, TN3, Full Dipole 100%, and TN5.

Uses ONLY original repository datasets (`sim_5k_v1.npz`, `real_v2.npz`) and original archive
checkpoints (`runs/sim_v1/`). Does NOT synthesize or re-implement any FEM solver (TN4 remains
paused until the original `fem_lib_v1.npz` / `ectinv` archive is restored).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / "colab_pack"
ZIP_PATH = ROOT / "colab_pack.zip"

SCRIPTS_TO_COPY = [
    "scripts/run_sim.py",
    "scripts/run_real.py",
    "scripts/benchmark_inference.py",
    "scripts/eval_hybrid.py",
    "scripts/summarize_ablation.py",
]

TESTS_TO_COPY = [
    "tests/test_physics.py",
    "tests/test_semisup.py",
    "tests/test_supplemental.py",
    "tests/fixtures/golden_maps.npz",
]

# Original archive checkpoints needed by TN1 (latency) & TN5 (hybrid pinn_aug vs sup)
CHECKPOINTS_TO_COPY = [
    f"runs/sim_v1/{arm}_p1_s{s}/model.pt"
    for arm in ("pinn_aug", "sup")
    for s in (0, 1, 2)
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_pack_sha256(file_hashes: dict[str, dict]) -> str:
    canonical = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def make_cell(cell_type: str, source: str) -> dict:
    lines = [ln + "\n" for ln in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    cell = {"cell_type": cell_type, "metadata": {}, "source": lines}
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def make_notebook(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


SETUP_CELL = r"""from google.colab import drive
import hashlib, json, os, shutil, sys, zipfile, torch

# Dừng sớm nếu phiên Colab chưa cấp GPU (tránh chạy nhầm 12.000 bước trên CPU)
ALLOW_CPU_FALLBACK = False
if not ALLOW_CPU_FALLBACK and not torch.cuda.is_available():
    raise RuntimeError(
        'Phiên Colab hiện KHÔNG có GPU! Vào Runtime -> Change runtime type -> Hardware accelerator -> GPU rồi chạy lại.'
    )

drive.mount('/content/drive')

# --- Cấu hình đường dẫn trên Google Drive ---
DRIVE_ROOT = '/content/drive/MyDrive/epr_ect_colab'
PACK_ZIP   = os.path.join(DRIVE_ROOT, 'colab_pack.zip')
DRIVE_PACK = os.path.join(DRIVE_ROOT, 'colab_pack')
LOCAL_PACK = '/content/colab_pack'
OUT_RUNS   = os.path.join(DRIVE_ROOT, 'outputs', 'runs')
os.makedirs(OUT_RUNS, exist_ok=True)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _pack_hash(files_dict: dict) -> str:
    canonical = json.dumps(files_dict, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(canonical).hexdigest()


def _read_zip_pack_sha256(zip_path: str):
    if not os.path.isfile(zip_path):
        return None
    with zipfile.ZipFile(zip_path, 'r') as zf:
        with zf.open('colab_pack/pack_manifest.json') as f:
            man = json.load(f)
    declared = man.get('pack_sha256')
    files = man.get('files', {})
    if not declared or _pack_hash(files) != declared:
        raise ValueError(f'colab_pack.zip có pack_manifest.json không hợp lệ: {zip_path}')
    return declared


def _verify_pack_dir(pack_dir: str, expected_pack_sha256=None):
    man_p = os.path.join(pack_dir, 'pack_manifest.json')
    if not os.path.isfile(man_p):
        return False, 'missing_pack_manifest', None
    try:
        with open(man_p, encoding='utf-8') as f:
            man = json.load(f)
        declared = man.get('pack_sha256')
        files = man.get('files')
        if not declared or not isinstance(files, dict) or _pack_hash(files) != declared:
            return False, 'manifest_corrupt_or_hash_mismatch', None
        if expected_pack_sha256 is not None and declared != expected_pack_sha256:
            return False, f'pack_version_mismatch(dir={declared[:12]}!=zip={expected_pack_sha256[:12]})', declared
        for rel, info in files.items():
            fp = os.path.join(pack_dir, rel)
            if not os.path.isfile(fp) or os.path.getsize(fp) != info['size_bytes'] or _sha256(fp) != info['sha256']:
                return False, f'file_sha256_mismatch:{rel}', declared
        return True, 'ok', declared
    except Exception as exc:
        return False, f'verify_error:{exc}', None


# Step 1: Đối chiếu SHA-256 giữa colab_pack.zip và thư mục giải nén — chỉ bỏ qua giải nén khi ĐÚNG phiên bản & đủ SHA-256!
zip_sha = _read_zip_pack_sha256(PACK_ZIP) if os.path.isfile(PACK_ZIP) else None
if zip_sha is not None:
    ok_local, why_local, sha_local = _verify_pack_dir(LOCAL_PACK, expected_pack_sha256=zip_sha)
    ok_drive, why_drive, sha_drive = (False, 'skipped', None) if ok_local else _verify_pack_dir(DRIVE_PACK, expected_pack_sha256=zip_sha)
    if ok_local:
        PACK_DIR, PACK_SHA256 = LOCAL_PACK, sha_local
        print(f'[Step 1] Verified /content/colab_pack matches ZIP ({PACK_SHA256[:12]}) via full SHA-256 -> SKIP unzip.')
    elif ok_drive:
        PACK_DIR, PACK_SHA256 = DRIVE_PACK, sha_drive
        print(f'[Step 1] Verified Drive colab_pack matches ZIP ({PACK_SHA256[:12]}) via full SHA-256 -> SKIP unzip.')
    else:
        print(f'[Step 1] Extracting fresh colab_pack.zip ({zip_sha[:12]}) [local:{why_local}, drive:{why_drive}] ...')
        if os.path.isdir(LOCAL_PACK):
            shutil.rmtree(LOCAL_PACK)
        shutil.unpack_archive(PACK_ZIP, '/content')
        ok_after, why_after, sha_after = _verify_pack_dir(LOCAL_PACK, expected_pack_sha256=zip_sha)
        assert ok_after, f'Extracted colab_pack failed SHA-256 verification: {why_after}'
        PACK_DIR, PACK_SHA256 = LOCAL_PACK, sha_after
        print(f'[Step 1] Fresh extraction verified ({PACK_SHA256[:12]}).')
else:
    ok_local, why_local, sha_local = _verify_pack_dir(LOCAL_PACK)
    ok_drive, why_drive, sha_drive = (False, 'skipped', None) if ok_local else _verify_pack_dir(DRIVE_PACK)
    if ok_local:
        PACK_DIR, PACK_SHA256 = LOCAL_PACK, sha_local
        print(f'[Step 1] Verified /content/colab_pack ({PACK_SHA256[:12]}) via full SHA-256.')
    elif ok_drive:
        PACK_DIR, PACK_SHA256 = DRIVE_PACK, sha_drive
        print(f'[Step 1] Verified Drive colab_pack ({PACK_SHA256[:12]}) via full SHA-256.')
    else:
        raise FileNotFoundError(
            f'Không tìm thấy colab_pack hợp lệ (local:{why_local}, drive:{why_drive}) và không có {PACK_ZIP}.'
        )

CUR_GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
CUR_ENV_ID = f"{CUR_GPU or 'CPU'}|torch={torch.__version__}|cuda={torch.version.cuda or 'none'}"

os.environ['PFL_DATA'] = os.path.join(PACK_DIR, 'data')
os.environ['PFL_RUNS'] = OUT_RUNS
os.environ['PFL_PACK_SHA256'] = PACK_SHA256
os.environ['PYTHONPATH'] = os.path.join(PACK_DIR, 'src')
if os.path.join(PACK_DIR, 'src') not in sys.path:
    sys.path.insert(0, os.path.join(PACK_DIR, 'src'))

print('PACK_DIR   :', PACK_DIR)
print('PACK_SHA256:', PACK_SHA256)
print('ENV_ID     :', CUR_ENV_ID)
print('PFL_DATA   :', os.environ['PFL_DATA'])
print('PFL_RUNS   :', os.environ['PFL_RUNS'])
"""

PREFLIGHT_CELL = r"""import json, os, subprocess, sys, time, torch
from pfl.eval.run_registry import code_fingerprint

checks_dir = os.path.join(os.environ['PFL_RUNS'], 'supplemental_checks')
os.makedirs(checks_dir, exist_ok=True)
out_json = os.path.join(checks_dir, 'preflight_tests.json')
cur_code = code_fingerprint()

skip_pytest = False
if os.path.isfile(out_json):
    try:
        with open(out_json, encoding='utf-8') as f:
            prev = json.load(f)
        if (
            prev.get('passed') is True
            and prev.get('pack_sha256') == PACK_SHA256
            and prev.get('env_id') == CUR_ENV_ID
            and prev.get('code_sha256') == cur_code
        ):
            print(f'[Step 1] Pre-flight pytest already PASSED for pack={PACK_SHA256[:12]} & env=[{CUR_ENV_ID}] -> SKIP.')
            skip_pytest = True
    except Exception:
        pass

if not skip_pytest:
    cmd = [
        sys.executable, '-m', 'pytest',
        'tests/test_physics.py',
        'tests/test_semisup.py',
        'tests/test_supplemental.py',
        '-v', '-m', 'not slow',
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=PACK_DIR, env=os.environ.copy(), capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr)
    report = {
        'command': ' '.join(cmd),
        'returncode': proc.returncode,
        'passed': proc.returncode == 0,
        'pack_sha256': PACK_SHA256,
        'code_sha256': cur_code,
        'env_id': CUR_ENV_ID,
        'gpu_name': CUR_GPU,
        'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda,
        'elapsed_s': elapsed,
        'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'stdout': proc.stdout,
        'stderr': proc.stderr,
    }
    tmp = out_json + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    os.replace(tmp, out_json)
    print(f'Saved pre-flight check to {out_json}')
    assert proc.returncode == 0, 'Pre-flight pytest FAILED!'
"""


def build_nb0_master() -> dict:
    cells = [
        make_cell(
            "markdown",
            "# 00 — Master Pipeline Colab (TN1 + TN5 + TN2/TN3 + Đối Chứng `sup 100%`)\n\n"
            "Chỉ dùng **100% dữ liệu & checkpoint gốc của dự án** (`sim_5k_v1.npz`, `real_v2.npz`, `runs/sim_v1/`). "
            "Mọi bước đều có cổng xác minh chặt (SHA-256 gói, cấu hình đo, GPU/PyTorch/CUDA `env_id`, TF32=False):\n"
            "- **Step 1:** Kiểm tra GPU, đối chiếu SHA-256 `colab_pack.zip` với thư mục giải nén (chỉ bỏ qua giải nén khi khớp đúng phiên bản), chạy Pre-flight `pytest` gắn với `pack_sha256` & `env_id`.\n"
            "- **Step 2 (TN1):** Xác minh 2 tầng template 9/10 + đo latency GPU/CPU FP32 (tắt TF32) + 3 mốc lưới + 10/10 fold Physics FT.\n"
            "- **Step 3 (TN5):** Hybrid 5 lớp cục bộ + fallback không rò rỉ fold (`pinn_aug` & `sup`, đo thật bấm giờ live + 300 mô phỏng đo ghép cặp cùng chỉ số scan).\n"
            "- **Step 4 (TN2 & TN3 + Đối chứng `sup 100%`):** 33 lượt bắt buộc khóa chặt 1 môi trường `env_lock.json` (`--require-cuda --strict-fp32`) + tùy chọn mở rộng.\n"
            "- **Step 5 (`FINAL_AUDIT`):** Chỉ xuất `results_for_paper.zip` khi đủ 4/4 cổng bắt buộc đạt; nếu còn thiếu/dở sẽ xuất `results_PARTIAL_INCOMPLETE.zip`.\n\n"
            "*(TN4 Dipole→FEM tạm để riêng, chỉ chạy khi khôi phục được bộ dữ liệu gốc `fem_lib_v1.npz` / `ectinv`.)*",
        ),
        make_cell(
            "code",
            "# === Tùy chọn cấu hình ===\n"
            "RUN_OPTIONAL_EXTRAS = False        # True: chạy thêm 15 lượt tùy chọn (12 pinn_aug/pinn_aug_hard + 3 pinn_lab_eq7 100%)\n"
            "RUN_OPTIONAL_FULL100_REAL = False  # True: chạy thêm nhánh mở rộng 4D Real LOCO + Hybrid cho sup 100% (ft_pinn dùng train-pool EPR)\n",
        ),
        make_cell("code", SETUP_CELL),
        make_cell("code", PREFLIGHT_CELL),
        make_cell("markdown", "## Step 2: TN1 — Đo Thời Gian Suy Luận, Grid Scaling & Physics FT"),
        make_cell(
            "code",
            r"""import os, subprocess, sys, pandas as pd
from pfl.eval.pipeline_gates import check_tn1_completed

lat_dir = os.path.join(os.environ['PFL_RUNS'], 'supplemental_latency')
lat_csv = os.path.join(lat_dir, 'latency.csv')
tn1_ckpt = os.path.join(PACK_DIR, 'checkpoints', 'sim_v1', 'pinn_aug_p1_s0', 'model.pt')
ref_json = os.path.join(PACK_DIR, 'reference', 'real_physics_check.json')
sim_p = os.path.join(os.environ['PFL_DATA'], 'sim_5k_v1.npz')
real_p = os.path.join(os.environ['PFL_DATA'], 'real_v2.npz')

expected_tn1_cfg = {
    'devices': ['cuda', 'cpu'] if CUR_GPU else ['cpu'],
    'gpu_warmup': 20, 'gpu_runs': 100,
    'cpu_warmup': 3, 'cpu_runs': 20, 'cpu_template_runs': 3,
    'physics_ft_folds': 10, 'physics_ft_steps': 400,
    'skip_cpu_242k': True, 'smoke': False,
}

done_tn1, why_tn1 = check_tn1_completed(
    lat_dir, expected_tn1_cfg, CUR_ENV_ID, PACK_SHA256, tn1_ckpt, sim_p, real_p, ref_json
)
if done_tn1:
    print(f'[Step 2] TN1 latency verified (pack={PACK_SHA256[:12]}, env=[{CUR_ENV_ID}]) -> SKIP.')
else:
    print(f'[Step 2] Running TN1 latency benchmark (reason: {why_tn1}) ...')
    cmd = [
        sys.executable, 'scripts/benchmark_inference.py',
        '--checkpoint', tn1_ckpt,
        '--reference-json', ref_json,
        '--out-dir', lat_dir,
        '--gpu-warmup', '20', '--gpu-runs', '100',
        '--cpu-warmup', '3', '--cpu-runs', '20', '--cpu-template-runs', '3',
        '--physics-ft-folds', '10', '--physics-ft-steps', '400',
        '--skip-cpu-242k',
    ]
    subprocess.run(cmd, cwd=PACK_DIR, env=os.environ.copy(), check=True)

display(pd.read_csv(lat_csv)[['device', 'method', 'unit', 'batch_size', 'n_templates', 'median_ms', 'p95_ms', 'p95_exploratory']])
""",
        ),
        make_cell("markdown", "## Step 3: TN5 — Hybrid CNN + Local 5-Class Template + Fallback (`pinn_aug` & `sup`)"),
        make_cell(
            "code",
            r"""import os, subprocess, sys, pandas as pd
from pfl.eval.pipeline_gates import check_tn5_completed

hyb_dir = os.path.join(os.environ['PFL_RUNS'], 'supplemental_hybrid')
hyb_csv = os.path.join(hyb_dir, 'hybrid_summary.csv')
ref_json = os.path.join(PACK_DIR, 'reference', 'real_physics_check.json')
sim_p = os.path.join(os.environ['PFL_DATA'], 'sim_5k_v1.npz')
real_p = os.path.join(os.environ['PFL_DATA'], 'real_v2.npz')
ckpts = [
    os.path.join(PACK_DIR, 'checkpoints', 'sim_v1', f'{arm}_p1_s{s}', 'model.pt')
    for arm in ('pinn_aug', 'sup') for s in (0, 1, 2)
]
expected_tn5_cfg = {
    'prespecified_radii': [2, 2, 3],
    'prespecified_q': 0.95,
    'ft_steps': 400,
    'time_repeats': 5,
    'sim_test_n': 300,
    'skip_sweep': False,
    'smoke': False,
}

done_tn5, why_tn5 = check_tn5_completed(
    hyb_dir, expected_tn5_cfg, CUR_ENV_ID, PACK_SHA256, ckpts, sim_p, real_p, ref_json
)
if done_tn5:
    print(f'[Step 3] TN5 hybrid verified (pack={PACK_SHA256[:12]}, env=[{CUR_ENV_ID}]) -> SKIP.')
else:
    print(f'[Step 3] Running TN5 hybrid evaluation (reason: {why_tn5}) ...')
    cmd = [
        sys.executable, 'scripts/eval_hybrid.py',
        '--checkpoints', *ckpts,
        '--reference-json', ref_json,
        '--out-dir', hyb_dir,
        '--prespecified-radii', '2,2,3',
        '--prespecified-q', '0.95',
        '--ft-steps', '400',
        '--time-repeats', '5',
        '--sim-test-n', '300',
    ]
    subprocess.run(cmd, cwd=PACK_DIR, env=os.environ.copy(), check=True)

df_h = pd.read_csv(hyb_csv)
print('=== Real 5 kHz LOCO (10 cracks, prespecified) ===')
display(df_h[(df_h['domain'] == 'real_5k_loco') & df_h['protocol'].isin(['reference_full_grid', 'prespecified_loco'])][
    ['pre_arm', 'source', 'seed', 'crack_acc', 'scan_acc', 'agreement_crack_with_full',
     'per_class_global_opt_retention', 'fallback_rate', 'median_ms_per_scan', 'p95_ms_per_scan', 'speedup_median']
])
print('=== Simulated 300 stratified maps (paired full vs hybrid timing) ===')
display(df_h[df_h['domain'].str.startswith('sim_test_')][
    ['domain', 'pre_arm', 'source', 'seed', 'scan_acc', 'n_scans_timed',
     'per_class_global_opt_retention', 'fallback_rate', 'median_ms_per_scan', 'speedup_median']
])
""",
        ),
        make_cell("markdown", "## Step 4: TN2 & TN3 + Đối Chứng `sup 100%` (33 lượt bắt buộc, khóa chặt 1 môi trường GPU)"),
        make_cell(
            "code",
            r"""import os, subprocess, sys, pandas as pd
from pfl.eval.pipeline_gates import check_tn5_completed

# 4A: 24 lượt lõi (sup, pinn, pinn_hard, pinn_lab_epr x 55, 230 x 3 seed)
subprocess.run([
    sys.executable, 'scripts/run_sim.py',
    '--arms', 'sup', 'pinn', 'pinn_hard', 'pinn_lab_epr',
    '--percents', '0.25', '1', '--seeds', '0', '1', '2',
    '--steps', '12000', '--study', 'supplemental_ablation', '--strict-fp32', '--require-cuda',
], cwd=PACK_DIR, env=os.environ.copy(), check=True)

# 4B: 6 lượt nối cầu tại 230 nhãn (pinn_legacy, pinn_lab_eq7 x 3 seed)
subprocess.run([
    sys.executable, 'scripts/run_sim.py',
    '--arms', 'pinn_legacy', 'pinn_lab_eq7',
    '--percents', '1', '--seeds', '0', '1', '2',
    '--steps', '12000', '--study', 'supplemental_ablation', '--strict-fp32', '--require-cuda',
], cwd=PACK_DIR, env=os.environ.copy(), check=True)

# 4C: 3 lượt đối chứng supervised toàn tập train dipole (sup tại 100% = 23,148 nhãn x 3 seed)
subprocess.run([
    sys.executable, 'scripts/run_sim.py',
    '--arms', 'sup',
    '--percents', '100', '--seeds', '0', '1', '2',
    '--steps', '12000', '--study', 'supplemental_ablation', '--strict-fp32', '--require-cuda',
], cwd=PACK_DIR, env=os.environ.copy(), check=True)

if RUN_OPTIONAL_EXTRAS:
    subprocess.run([
        sys.executable, 'scripts/run_sim.py',
        '--arms', 'pinn_aug', 'pinn_aug_hard',
        '--percents', '0.25', '1', '--seeds', '0', '1', '2',
        '--steps', '12000', '--study', 'supplemental_ablation', '--strict-fp32', '--require-cuda',
    ], cwd=PACK_DIR, env=os.environ.copy(), check=True)
    subprocess.run([
        sys.executable, 'scripts/run_sim.py',
        '--arms', 'pinn_lab_eq7',
        '--percents', '100', '--seeds', '0', '1', '2',
        '--steps', '12000', '--study', 'supplemental_ablation', '--strict-fp32', '--require-cuda',
    ], cwd=PACK_DIR, env=os.environ.copy(), check=True)

# Tổng hợp bảng ablation + xác minh đủ 33/33 lượt trong cùng 1 môi trường GPU/PyTorch/CUDA
subprocess.run([
    sys.executable, 'scripts/summarize_ablation.py',
    '--study', 'supplemental_ablation', '--require-strict-fp32',
], cwd=PACK_DIR, env=os.environ.copy(), check=True)

ab_dir = os.path.join(os.environ['PFL_RUNS'], 'supplemental_ablation')
display(pd.read_csv(os.path.join(ab_dir, 'ablation_summary.csv'))[
    ['env_id', 'n_labels', 'arm', 'n_seeds', 'clean_acc_mean', 'clean_acc_sd', 'noisy_acc_mean',
     'clean_mae_W_mean', 'clean_mae_L_mean', 'clean_mae_D_mean']
])
display(pd.read_csv(os.path.join(ab_dir, 'ablation_paired_deltas.csv'))[
    ['env_id', 'comparison', 'n_labels', 'seed', 'delta_clean_acc', 'delta_noisy_acc',
     'delta_clean_mae_W', 'delta_clean_mae_L', 'delta_clean_mae_D']
])

# 4D (MỞ RỘNG TÙY CHỌN): Thích nghi đo thật & Hybrid cho đối chứng sup 100% (ft_pinn dùng biến thể train-pool EPR)
if RUN_OPTIONAL_FULL100_REAL:
    subprocess.run([
        sys.executable, 'scripts/run_real.py',
        '--pre-study', 'supplemental_ablation',
        '--pre-arms', 'sup', '--percent', '100', '--seeds', '0', '1', '2',
        '--ft-arms', 'zero_shot', 'ft_sup', 'ft_pinn', 'ft_ent',
        '--study', 'supplemental_real_full100_trainpool', '--strict-fp32',
    ], cwd=PACK_DIR, env=os.environ.copy(), check=True)
    hyb100_dir = os.path.join(os.environ['PFL_RUNS'], 'supplemental_hybrid_full100')
    ckpts_100 = [os.path.join(ab_dir, f'sup_p100_s{s}', 'model.pt') for s in (0, 1, 2)]
    ref_json = os.path.join(PACK_DIR, 'reference', 'real_physics_check.json')
    sim_p = os.path.join(os.environ['PFL_DATA'], 'sim_5k_v1.npz')
    real_p = os.path.join(os.environ['PFL_DATA'], 'real_v2.npz')
    cfg100 = {
        'prespecified_radii': [2, 2, 3], 'prespecified_q': 0.95,
        'ft_steps': 400, 'time_repeats': 5, 'sim_test_n': 300, 'skip_sweep': False, 'smoke': False,
    }
    ok100, why100 = check_tn5_completed(hyb100_dir, cfg100, CUR_ENV_ID, PACK_SHA256, ckpts_100, sim_p, real_p, ref_json)
    if not ok100:
        print(f'[Step 4D] Running Hybrid for sup 100% (reason: {why100}) ...')
        subprocess.run([
            sys.executable, 'scripts/eval_hybrid.py',
            '--checkpoints', *ckpts_100,
            '--reference-json', ref_json,
            '--out-dir', hyb100_dir,
            '--prespecified-radii', '2,2,3', '--prespecified-q', '0.95',
            '--ft-steps', '400', '--time-repeats', '5', '--sim-test-n', '300',
        ], cwd=PACK_DIR, env=os.environ.copy(), check=True)
else:
    print('[Step 4D] Skipped optional real-adaptation/hybrid for sup 100% (set RUN_OPTIONAL_FULL100_REAL = True to enable).')
""",
        ),
        make_cell("markdown", "## Step 5: Kiểm Toán Tổng Thể & Xuất ZIP Có Cổng Kiểm Duyệt (`FINAL_AUDIT`)"),
        make_cell(
            "code",
            r"""import json, os
from pfl.eval.pipeline_gates import audit_and_package_results

summary = audit_and_package_results(os.environ['PFL_RUNS'], expected_pack_sha256=PACK_SHA256)
print(json.dumps(summary, indent=2))
if summary['all_required_passed']:
    print(f"\n[OK] Đủ 4/4 cổng bắt buộc -> đã xuất gói chính thức: {summary['exported_zip']} ({summary['exported_zip_mb']:.2f} MB)")
else:
    print(
        f"\n[WARNING] Chưa đạt đủ cổng bắt buộc ({summary['blocking_reasons']}) -> "
        f"KHÔNG tạo results_for_paper.zip; đã lưu gói tạm: {summary['exported_zip']} ({summary['exported_zip_mb']:.2f} MB)"
    )
""",
        ),
    ]
    return make_notebook(cells)


def build_nb1_latency_and_hybrid() -> dict:
    cells = [
        make_cell(
            "markdown",
            "# 01 — TN1 (Inference Latency & Grid Scaling) + TN5 (Hybrid CNN + Template)\n\n"
            "- Step 1: Kiểm tra GPU, đối chiếu SHA-256 gói & Pre-flight `pytest`.\n"
            "- **TN1:** Xác minh 2 tầng (9/10), GPU/CPU FP32 (tắt TF32), 3 mốc lưới `33.060 / 63.365 / 242.535`, 10/10 fold Physics FT.\n"
            "- **TN5:** Hybrid 5 lớp + fallback không rò rỉ fold (`pinn_aug` & `sup`, đo thật + 300 mô phỏng ghép cặp).",
        ),
        make_cell("code", SETUP_CELL),
        make_cell("code", PREFLIGHT_CELL),
        make_cell(
            "code",
            r"""import os, subprocess, sys
from pfl.eval.pipeline_gates import check_tn1_completed

lat_dir = os.path.join(os.environ['PFL_RUNS'], 'supplemental_latency')
tn1_ckpt = os.path.join(PACK_DIR, 'checkpoints', 'sim_v1', 'pinn_aug_p1_s0', 'model.pt')
ref_json = os.path.join(PACK_DIR, 'reference', 'real_physics_check.json')
sim_p = os.path.join(os.environ['PFL_DATA'], 'sim_5k_v1.npz')
real_p = os.path.join(os.environ['PFL_DATA'], 'real_v2.npz')
expected_tn1_cfg = {
    'devices': ['cuda', 'cpu'] if CUR_GPU else ['cpu'],
    'gpu_warmup': 20, 'gpu_runs': 100,
    'cpu_warmup': 3, 'cpu_runs': 20, 'cpu_template_runs': 3,
    'physics_ft_folds': 10, 'physics_ft_steps': 400,
    'skip_cpu_242k': True, 'smoke': False,
}
done_tn1, why_tn1 = check_tn1_completed(lat_dir, expected_tn1_cfg, CUR_ENV_ID, PACK_SHA256, tn1_ckpt, sim_p, real_p, ref_json)
if done_tn1:
    print(f'[TN1] Already verified for pack={PACK_SHA256[:12]} & env=[{CUR_ENV_ID}] -> SKIP.')
else:
    print(f'[TN1] Running (reason: {why_tn1}) ...')
    subprocess.run([
        sys.executable, 'scripts/benchmark_inference.py',
        '--checkpoint', tn1_ckpt,
        '--reference-json', ref_json,
        '--out-dir', lat_dir,
        '--gpu-warmup', '20', '--gpu-runs', '100',
        '--cpu-warmup', '3', '--cpu-runs', '20', '--cpu-template-runs', '3',
        '--physics-ft-folds', '10', '--physics-ft-steps', '400',
        '--skip-cpu-242k',
    ], cwd=PACK_DIR, env=os.environ.copy(), check=True)
""",
        ),
        make_cell(
            "code",
            r"""import os, subprocess, sys
from pfl.eval.pipeline_gates import check_tn5_completed

hyb_dir = os.path.join(os.environ['PFL_RUNS'], 'supplemental_hybrid')
ref_json = os.path.join(PACK_DIR, 'reference', 'real_physics_check.json')
sim_p = os.path.join(os.environ['PFL_DATA'], 'sim_5k_v1.npz')
real_p = os.path.join(os.environ['PFL_DATA'], 'real_v2.npz')
ckpts = [
    os.path.join(PACK_DIR, 'checkpoints', 'sim_v1', f'{arm}_p1_s{s}', 'model.pt')
    for arm in ('pinn_aug', 'sup') for s in (0, 1, 2)
]
expected_tn5_cfg = {
    'prespecified_radii': [2, 2, 3], 'prespecified_q': 0.95,
    'ft_steps': 400, 'time_repeats': 5, 'sim_test_n': 300, 'skip_sweep': False, 'smoke': False,
}
done_tn5, why_tn5 = check_tn5_completed(hyb_dir, expected_tn5_cfg, CUR_ENV_ID, PACK_SHA256, ckpts, sim_p, real_p, ref_json)
if done_tn5:
    print(f'[TN5] Already verified for pack={PACK_SHA256[:12]} & env=[{CUR_ENV_ID}] -> SKIP.')
else:
    print(f'[TN5] Running (reason: {why_tn5}) ...')
    subprocess.run([
        sys.executable, 'scripts/eval_hybrid.py',
        '--checkpoints', *ckpts,
        '--reference-json', ref_json,
        '--out-dir', hyb_dir,
        '--prespecified-radii', '2,2,3', '--prespecified-q', '0.95',
        '--ft-steps', '400', '--time-repeats', '5', '--sim-test-n', '300',
    ], cwd=PACK_DIR, env=os.environ.copy(), check=True)
""",
        ),
    ]
    return make_notebook(cells)


def build_nb2_ablation_epr() -> dict:
    cells = [
        make_cell(
            "markdown",
            "# 02 — TN2 & TN3 + Đối Chứng Supervised Toàn Tập Train Dipole (`sup 100%`) — 33 Lượt Bắt Buộc\n\n"
            "- 24 lượt lõi (`sup`, `pinn`, `pinn_hard`, `pinn_lab_epr` × 55/230 × 3 seed) + 6 lượt nối cầu 230 nhãn (`pinn_legacy`, `pinn_lab_eq7`) + **3 lượt đối chứng `sup 100%`**.\n"
            "- Khóa chặt môi trường GPU/PyTorch/CUDA (`env_lock.json`, `--require-cuda --strict-fp32`) để không trộn GPU khác loại.\n"
            "- Tùy chọn ở cell cuối: +15 lượt mở rộng (`12 aug + 3 pinn_lab_eq7 100%`) và nhánh mở rộng 4D Real LOCO.",
        ),
        make_cell("code", SETUP_CELL),
        make_cell("code", PREFLIGHT_CELL),
        make_cell(
            "code",
            r"""import os, subprocess, sys
for cmd in (
    [sys.executable, 'scripts/run_sim.py', '--arms', 'sup', 'pinn', 'pinn_hard', 'pinn_lab_epr',
     '--percents', '0.25', '1', '--seeds', '0', '1', '2', '--steps', '12000', '--study', 'supplemental_ablation', '--strict-fp32', '--require-cuda'],
    [sys.executable, 'scripts/run_sim.py', '--arms', 'pinn_legacy', 'pinn_lab_eq7',
     '--percents', '1', '--seeds', '0', '1', '2', '--steps', '12000', '--study', 'supplemental_ablation', '--strict-fp32', '--require-cuda'],
    [sys.executable, 'scripts/run_sim.py', '--arms', 'sup',
     '--percents', '100', '--seeds', '0', '1', '2', '--steps', '12000', '--study', 'supplemental_ablation', '--strict-fp32', '--require-cuda'],
    [sys.executable, 'scripts/summarize_ablation.py', '--study', 'supplemental_ablation', '--require-strict-fp32'],
):
    subprocess.run(cmd, cwd=PACK_DIR, env=os.environ.copy(), check=True)
""",
        ),
        make_cell(
            "code",
            r"""RUN_OPTIONAL_EXTRAS = False        # True: thêm 15 lượt (12 pinn_aug/pinn_aug_hard + 3 pinn_lab_eq7 100%)
RUN_OPTIONAL_FULL100_REAL = False  # True: thêm nhánh mở rộng 4D Real LOCO cho sup 100% (ft_pinn dùng train-pool EPR)
if RUN_OPTIONAL_EXTRAS:
    import subprocess, sys
    for cmd in (
        [sys.executable, 'scripts/run_sim.py', '--arms', 'pinn_aug', 'pinn_aug_hard',
         '--percents', '0.25', '1', '--seeds', '0', '1', '2', '--steps', '12000', '--study', 'supplemental_ablation', '--strict-fp32', '--require-cuda'],
        [sys.executable, 'scripts/run_sim.py', '--arms', 'pinn_lab_eq7',
         '--percents', '100', '--seeds', '0', '1', '2', '--steps', '12000', '--study', 'supplemental_ablation', '--strict-fp32', '--require-cuda'],
        [sys.executable, 'scripts/summarize_ablation.py', '--study', 'supplemental_ablation', '--require-strict-fp32'],
    ):
        subprocess.run(cmd, cwd=PACK_DIR, env=os.environ.copy(), check=True)
if RUN_OPTIONAL_FULL100_REAL:
    import subprocess, sys
    subprocess.run([
        sys.executable, 'scripts/run_real.py', '--pre-study', 'supplemental_ablation', '--pre-arms', 'sup',
        '--percent', '100', '--seeds', '0', '1', '2', '--ft-arms', 'zero_shot', 'ft_sup', 'ft_pinn', 'ft_ent',
        '--study', 'supplemental_real_full100_trainpool', '--strict-fp32',
    ], cwd=PACK_DIR, env=os.environ.copy(), check=True)
""",
        ),
    ]
    return make_notebook(cells)


README_COLAB = """# Hướng Dẫn Chạy Gói Thí Nghiệm Bổ Sung Trên Google Colab

Gói này chỉ sử dụng **100% dữ liệu và checkpoint gốc** của dự án (`sim_5k_v1.npz`, `real_v2.npz`, `runs/sim_v1/`). Không chứa bất kỳ solver FEM tự viết nào (TN4 tạm để riêng chờ khôi phục `fem_lib_v1.npz` gốc từ repo `ectinv`).

## Bước 1 — Upload lên Google Drive
- Tạo thư mục `MyDrive/epr_ect_colab/` và upload **2 tệp**:
  1. `colab_pack.zip` (~115 MB)
  2. `00_master_pipeline_colab.ipynb` (lấy trong `colab_pack/notebooks/`)

## Bước 2 — Chạy trên Google Colab
- Mở `00_master_pipeline_colab.ipynb` bằng Google Colaboratory → **Runtime → Change runtime type → GPU** → **Run all**.
- **Step 1** kiểm tra GPU, đối chiếu `pack_sha256` của `colab_pack.zip` với thư mục giải nén và kiểm tra SHA-256 toàn bộ tệp (tự giải nén lại nếu bạn upload ZIP phiên bản mới).
- **Step 2 (TN1)** và **Step 3 (TN5)** chỉ bỏ qua khi khớp đầy đủ `pack_sha256`, `env_id` (GPU/PyTorch/CUDA), cấu hình và SHA-256 đầu vào.
- **Step 4 (33 lượt ablation)** khóa chặt 1 môi trường trong `env_lock.json` để tránh trộn GPU khác loại giữa các phiên Colab.
- **Step 5 (`FINAL_AUDIT`)** chỉ tạo `outputs/results_for_paper.zip` khi đủ 4/4 cổng bắt buộc đạt; nếu còn thiếu/dở sẽ tạo `outputs/results_PARTIAL_INCOMPLETE.zip`.

## Bước 3 — Tải kết quả về máy
- Tải tệp gọn nhẹ `MyDrive/epr_ect_colab/outputs/results_for_paper.zip` về máy.
"""


def _remove_readonly(func, path, _exc):
    os.chmod(path, 0o700)
    func(path)


def main() -> None:
    if PACK_DIR.exists():
        shutil.rmtree(PACK_DIR, onerror=_remove_readonly)
    PACK_DIR.mkdir(parents=True)

    shutil.copytree(
        ROOT / "src" / "pfl",
        PACK_DIR / "src" / "pfl",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    for rel in SCRIPTS_TO_COPY + TESTS_TO_COPY:
        src = ROOT / rel
        dst = PACK_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    for rel in CHECKPOINTS_TO_COPY:
        src = ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing expected archive checkpoint: {src}")
        dst = PACK_DIR / "checkpoints" / Path(rel).relative_to("runs")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    sim_src = ROOT / "runs" / "manuscript_rerun_20261207" / "data" / "sim_5k_v1.npz"
    real_src = ROOT / "data" / "real_v2.npz"
    ref_src = ROOT / "reports" / "04_du_lieu" / "real_physics_check.json"
    (PACK_DIR / "data").mkdir(parents=True, exist_ok=True)
    (PACK_DIR / "reference").mkdir(parents=True, exist_ok=True)
    shutil.copy2(sim_src, PACK_DIR / "data" / "sim_5k_v1.npz")
    shutil.copy2(real_src, PACK_DIR / "data" / "real_v2.npz")
    shutil.copy2(ref_src, PACK_DIR / "reference" / "real_physics_check.json")

    nb_dir = PACK_DIR / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)
    for fname, nb in (
        ("00_master_pipeline_colab.ipynb", build_nb0_master()),
        ("01_latency_and_hybrid.ipynb", build_nb1_latency_and_hybrid()),
        ("02_ablation_epr.ipynb", build_nb2_ablation_epr()),
    ):
        with open(nb_dir / fname, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)

    with open(PACK_DIR / "README_COLAB.md", "w", encoding="utf-8") as f:
        f.write(README_COLAB)
    with open(PACK_DIR / "pytest.ini", "w", encoding="utf-8") as f:
        f.write("[pytest]\ntestpaths = tests\nmarkers =\n    slow: needs the frozen synthetic dataset or the GPU\n")

    file_hashes = {}
    for p in sorted(PACK_DIR.rglob("*")):
        if p.is_file():
            file_hashes[p.relative_to(PACK_DIR).as_posix()] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
    pack_sha = compute_pack_sha256(file_hashes)
    with open(PACK_DIR / "pack_manifest.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "pack_sha256": pack_sha,
                "n_files": len(file_hashes),
                "n_archive_checkpoints": len(CHECKPOINTS_TO_COPY),
                "files": file_hashes,
            },
            f,
            indent=2,
        )

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for p in sorted(PACK_DIR.rglob("*")):
            if p.is_file():
                arcname = Path("colab_pack") / p.relative_to(PACK_DIR)
                zf.write(p, arcname.as_posix())

    print(f"Built {PACK_DIR} ({len(file_hashes)} files, {len(CHECKPOINTS_TO_COPY)} archive checkpoints, pack_sha256={pack_sha[:12]})")
    print(f"Built {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024 ** 2):.2f} MB)")


if __name__ == "__main__":
    main()
