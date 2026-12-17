"""Run a slice of kaggle/real_items.json locally: uv run python scripts/run_real_items.py <k> <n>  (items k::n)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main() -> None:
    k, n = int(sys.argv[1]), int(sys.argv[2])
    with open(os.path.join(ROOT, "kaggle", "real_items.json")) as f:
        items = json.load(f)[k::n]
    for it in items:
        cmd = [sys.executable, "-u", os.path.join(ROOT, "scripts", "run_real.py"), "--pre-study", "sim_v1",
               "--pre-arms", it["pre_arm"], "--percent", str(it["percent"]), "--seeds", str(it["seed"]),
               "--ft-arms", *it["ft_arms"], "--study", "real_v1"]
        subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
