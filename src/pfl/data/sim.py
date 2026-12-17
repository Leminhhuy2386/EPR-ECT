"""Synthetic dataset: parsing the legacy CSV archive and loading the frozen npz."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from ..physics.constants import SHAPE_TO_IDX, SHAPES

HEADER_KEYS = ("N", "liff_off", "Csi", "K", "I", "f", "sicma", "mu", "G", "Res")


def parse_sim_csv(path: str) -> tuple[dict, dict, np.ndarray]:
    """Parse one legacy synthetic CSV.

    Layout: row 0 constant names, row 1 constant values, row 2 sample field names,
    row 3 sample values (shape, width, length, depth, angle, x_offset, y_offset),
    rows 4..35 the 32x32 raw Hz map.
    """
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    consts = dict(zip(lines[0].split(","), (float(v) for v in lines[1].split(","))))
    keys = lines[2].split(",")
    vals = lines[3].split(",")
    sample = {k: (v if k == "shape" else float(v)) for k, v in zip(keys, vals)}
    body = [ln for ln in lines[4:] if ln.strip()]
    raw = np.array([[float(x) for x in ln.split(",")] for ln in body], dtype=np.float64)
    return consts, sample, raw


@dataclass
class SimData:
    """Frozen synthetic dataset (see scripts/convert_data.py)."""

    raw_hz: np.ndarray  # (N, 32, 32) float64, raw simulated Hz map (before the probe transform)
    shape_idx: np.ndarray  # (N,) int64, index into SHAPES
    wld: np.ndarray  # (N, 3) float64, W, L, D in mm
    filenames: np.ndarray  # (N,) str
    freq: float = 5000.0
    lift_off: float = 1.0

    def __len__(self) -> int:
        return len(self.shape_idx)

    @property
    def shape_names(self) -> np.ndarray:
        return np.asarray(SHAPES)[self.shape_idx]


def load_sim(path: str) -> SimData:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Build it with: uv run python scripts/convert_data.py"
        )
    z = np.load(path, allow_pickle=False)
    return SimData(
        raw_hz=z["raw_hz"],
        shape_idx=z["shape_idx"].astype(np.int64),
        wld=z["wld"],
        filenames=z["filenames"],
        freq=float(z["freq"]),
        lift_off=float(z["lift_off"]),
    )


def shape_index(name: str) -> int:
    return SHAPE_TO_IDX[name]
