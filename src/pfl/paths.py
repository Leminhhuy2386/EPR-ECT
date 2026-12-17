"""Default locations. `PFL_DATA` and `PFL_RUNS` override them (e.g. on Kaggle)."""

from __future__ import annotations

import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Real-data label version: 2 = files 4-8 corrected (data/real/label_corrections_v2.json),
# confirmed by the experimenter on 2026-10-20. Every legacy real-data result used version 1.
REAL_VERSION = 2


def data_dir() -> str:
    return os.environ.get("PFL_DATA", os.path.join(REPO_ROOT, "data"))


def runs_dir() -> str:
    return os.environ.get("PFL_RUNS", os.path.join(REPO_ROOT, "runs"))


def sim_path(freq_khz: int = 5, version: int = 1) -> str:
    return os.path.join(data_dir(), f"sim_{freq_khz}k_v{version}.npz")


def real_path(version: int | None = None) -> str:
    version = REAL_VERSION if version is None else version
    return os.path.join(data_dir(), f"real_v{version}.npz")
