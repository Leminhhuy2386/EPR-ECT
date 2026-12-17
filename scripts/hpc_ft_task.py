"""One Slurm array task = one (pretrained run, fine-tuning arm) configuration of hpc/ft_items.json."""

from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
k = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ["SLURM_ARRAY_TASK_ID"])  # explicit index wins
with open(os.path.join(ROOT, "hpc", "ft_items.json")) as f:
    it = json.load(f)[k]
extra = sys.argv[2:]
cmd = [sys.executable, "-u", os.path.join(ROOT, "scripts", "run_fem_real.py"), "--pre-study", "fem_v1",
       "--pre-arms", it["pre_arm"], "--labels", str(it["n"]), "--seeds", str(it["seed"]), "--ft-arms", it["ft"],
       "--study", it.get("study", "fem_real_v1"), *extra]
print("task", k, it, flush=True)
sys.exit(subprocess.call(cmd))
