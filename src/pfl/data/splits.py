"""Split definitions as code, with leakage guards.

All functions return index arrays into the dataset they were given.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------- guards
def assert_disjoint(**sets: np.ndarray) -> None:
    """Raise if any two named index sets overlap."""
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = np.intersect1d(sets[a], sets[b])
            if inter.size:
                raise AssertionError(f"index sets {a!r} and {b!r} overlap ({inter.size} items)")


@dataclass
class Split:
    """Named index sets. `unlabeled` may be used only without labels (physics / TTA)."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    unlabeled: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    name: str = ""

    def __post_init__(self) -> None:
        assert_disjoint(train=self.train, val=self.val, test=self.test)
        assert_disjoint(train=self.train, unlabeled=self.unlabeled)
        assert_disjoint(val=self.val, unlabeled=self.unlabeled)

    def sizes(self) -> dict:
        return {k: int(len(getattr(self, k))) for k in ("train", "val", "test", "unlabeled")}


# --------------------------------------------------------------------------- legacy split
def _shuffle_split(n: int, test_size: float, rng: np.random.RandomState):
    """sklearn.model_selection.train_test_split(shuffle=True) index logic."""
    n_test = math.ceil(test_size * n)
    n_train = n - n_test
    perm = rng.permutation(n)
    return perm[n_test:n_test + n_train], perm[:n_test]


def legacy_split(n: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce the legacy 70/20/10 split (`cnn/main_percent_new.py:941-947`).

    Two chained `train_test_split(..., random_state=seed)` calls (test 0.10, then val 0.222),
    each with a fresh RandomState(seed). Returns (train_full, val, test) in legacy order.
    """
    temp, test = _shuffle_split(n, 0.10, np.random.RandomState(seed))
    tr_rel, va_rel = _shuffle_split(len(temp), 0.222, np.random.RandomState(seed))
    return temp[tr_rel], temp[va_rel], test


def class_subset(train_idx: np.ndarray, shape_idx: np.ndarray, percent: float, seed: int = 42) -> np.ndarray:
    """Nested per-class subset of the training set (`cnn/main_percent_new.py:955-971`).

    Positions refer to `train_idx`; the returned array holds dataset indices, sorted by position.
    """
    y = shape_idx[train_idx]
    parts = []
    for c in sorted(np.unique(y)):
        pos = np.where(y == c)[0]
        take = min(max(1, int(np.floor(len(pos) * percent / 100.0))), len(pos))
        order = np.random.default_rng(seed + int(c) * 10007).permutation(pos)
        parts.append(np.sort(order[:take]))
    return train_idx[np.sort(np.concatenate(parts))]


def legacy_percent_split(shape_idx: np.ndarray, percent: float, seed: int = 42) -> Split:
    train_full, val, test = legacy_split(len(shape_idx), seed)
    train = class_subset(train_full, shape_idx, percent, seed)
    unlabeled = np.setdiff1d(train_full, train)
    return Split(train=train, val=val, test=test, unlabeled=unlabeled, name=f"legacy_{percent:g}pct")


# --------------------------------------------------------------------------- RQ1 shifted splits
def region_split(
    in_test_region: np.ndarray,
    shape_idx: np.ndarray,
    percent: float,
    seed: int,
    val_frac: float = 0.2,
    name: str = "",
) -> Split:
    """Train/val come from outside the test region, test is the whole region.

    `percent` of the training-region samples (per class) are labelled; the rest of the
    training region forms the unlabelled pool.
    """
    rng = np.random.default_rng(seed)
    region = np.where(in_test_region)[0]
    rest = np.where(~in_test_region)[0]
    rest = rng.permutation(rest)
    n_val = int(round(val_frac * len(rest)))
    val, train_full = np.sort(rest[:n_val]), np.sort(rest[n_val:])
    train = class_subset(train_full, shape_idx, percent, seed)
    return Split(train=train, val=val, test=region, unlabeled=np.setdiff1d(train_full, train), name=name)


def depth_extrapolation(wld: np.ndarray, shape_idx: np.ndarray, percent: float, seed: int,
                        train_max: float = 1.9, test_min: float = 2.2) -> Split:
    """S1: train/val on D <= train_max, test on D >= test_min; the gap is discarded."""
    d = wld[:, 2]
    keep = (d <= train_max + 1e-9) | (d >= test_min - 1e-9)
    in_test = d >= test_min - 1e-9
    s = region_split(in_test & keep, shape_idx, percent, seed, name="S1_depth_extrap")
    gap = np.where(~keep)[0]
    return Split(train=np.setdiff1d(s.train, gap), val=np.setdiff1d(s.val, gap), test=s.test,
                 unlabeled=np.setdiff1d(s.unlabeled, gap), name=s.name)


def block_holdout(wld: np.ndarray, shape_idx: np.ndarray, percent: float, seed: int,
                  w_range=(0.6, 1.1), d_range=(1.0, 2.0)) -> Split:
    """S2: an interior (W, D) block is held out for testing (interpolation across a hole)."""
    w, d = wld[:, 0], wld[:, 2]
    in_block = (w >= w_range[0]) & (w <= w_range[1]) & (d >= d_range[0]) & (d <= d_range[1])
    return region_split(in_block, shape_idx, percent, seed, name="S2_block_hole")


# --------------------------------------------------------------------------- real-data protocols
@dataclass
class Fold:
    train: np.ndarray
    test: np.ndarray
    held_out_crack: int | None = None


def lodo_folds(crack_id: np.ndarray) -> list[Fold]:
    """Leave-one-crack-out: the held-out crack is excluded at every frequency and scan."""
    folds = []
    for c in np.unique(crack_id):
        test = np.where(crack_id == c)[0]
        train = np.where(crack_id != c)[0]
        assert_disjoint(train=train, test=test)
        assert not np.isin(c, crack_id[train])
        folds.append(Fold(train=train, test=test, held_out_crack=int(c)))
    return folds


def scan_repeat_split(freq: np.ndarray, scan: np.ndarray, at_freq: float = 5000.0) -> Fold:
    """Legacy Protocol 1 (diagnostic only): scan 1 -> scan 2 of the same cracks at one frequency."""
    at = freq == at_freq
    return Fold(train=np.where(at & (scan == 1))[0], test=np.where(at & (scan == 2))[0])
