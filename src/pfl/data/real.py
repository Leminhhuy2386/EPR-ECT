"""Real measurements (Experiment_1, Le et al. 2013): 10 cracks, 40 scans at 5/10/20 kHz."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass

import numpy as np

from ..physics.constants import SHAPE_TO_IDX, SHAPES

FREQ_DIRS = {"5khz": 5000.0, "10khz": 10000.0, "20khz": 20000.0}


def scan_index(filename: str) -> int:
    """1 for the first scan (`5khz_No3.csv`, `5khz_No3_.csv`), 2 for the repeat (`*_1.csv`)."""
    return 2 if filename.endswith("_1.csv") else 1


@dataclass
class RealData:
    maps: np.ndarray  # (N, 32, 32) float64, measured differential map as stored in the CSV
    shape_idx: np.ndarray  # (N,) int64
    wld: np.ndarray  # (N, 3) mm
    crack_id: np.ndarray  # (N,) int64, 1..10
    scan: np.ndarray  # (N,) int64, 1 or 2
    freq: np.ndarray  # (N,) float64, Hz
    filenames: np.ndarray  # (N,) str

    def __len__(self) -> int:
        return len(self.crack_id)

    @property
    def shape_names(self) -> np.ndarray:
        return np.asarray(SHAPES)[self.shape_idx]

    def subset(self, mask: np.ndarray) -> "RealData":
        mask = np.asarray(mask)
        return RealData(
            maps=self.maps[mask], shape_idx=self.shape_idx[mask], wld=self.wld[mask],
            crack_id=self.crack_id[mask], scan=self.scan[mask], freq=self.freq[mask],
            filenames=self.filenames[mask],
        )


def apply_label_corrections(r: "RealData", path: str) -> "RealData":
    """Overwrite shape and size of the crack numbers listed in a corrections file (all scans)."""
    import json
    with open(path, encoding="utf-8") as f:
        corr = json.load(f)["cracks"]
    shape_idx, wld = r.shape_idx.copy(), r.wld.copy()
    for k, v in corr.items():
        sel = r.crack_id == int(k)
        if not sel.any():
            raise KeyError(f"crack {k} not in the data")
        shape_idx[sel] = SHAPE_TO_IDX[v["shape"]]
        wld[sel] = (v["width"], v["length"], v["depth"])
    return RealData(maps=r.maps, shape_idx=shape_idx, wld=wld, crack_id=r.crack_id, scan=r.scan, freq=r.freq,
                    filenames=r.filenames)


def read_real_dir(root: str) -> RealData:
    """Read the raw CSV folders `<root>/{5khz,10khz,20khz}/` with their `labels.csv` (legacy labels, v1)."""
    rows = []
    for sub, freq in FREQ_DIRS.items():
        with open(os.path.join(root, sub, "labels.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                m = np.loadtxt(os.path.join(root, sub, r["filename"]), delimiter=",", dtype=np.float64)
                if m.shape != (32, 32):
                    raise ValueError(f"{r['filename']}: expected 32x32, got {m.shape}")
                rows.append((m, SHAPE_TO_IDX[r["shape"]],
                             (float(r["width"]), float(r["length"]), float(r["depth"])),
                             int(r["crack_no"]), scan_index(r["filename"]), freq, r["filename"]))
    rows.sort(key=lambda t: (t[5], t[3], t[4]))
    return RealData(
        maps=np.stack([t[0] for t in rows]),
        shape_idx=np.array([t[1] for t in rows], dtype=np.int64),
        wld=np.array([t[2] for t in rows], dtype=np.float64),
        crack_id=np.array([t[3] for t in rows], dtype=np.int64),
        scan=np.array([t[4] for t in rows], dtype=np.int64),
        freq=np.array([t[5] for t in rows], dtype=np.float64),
        filenames=np.array([t[6] for t in rows]),
    )


def load_real(path: str) -> RealData:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Build it with: uv run python scripts/convert_data.py")
    z = np.load(path, allow_pickle=False)
    return RealData(**{k: z[k] for k in ("maps", "shape_idx", "wld", "crack_id", "scan", "freq", "filenames")})


def load_real_default() -> RealData:
    """Frozen npz of the current label version if present, otherwise rebuilt from data/real/."""
    from .. import paths
    p = paths.real_path()
    if os.path.exists(p):
        return load_real(p)
    r = read_real_dir(os.path.join(paths.data_dir(), "real"))
    if paths.REAL_VERSION >= 2:
        r = apply_label_corrections(r, os.path.join(paths.data_dir(), "real", "label_corrections_v2.json"))
    return r
