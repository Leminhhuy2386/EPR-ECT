"""Sanity check: the compact FEM library reproduces the real scans at their v2 labels
(same procedure as ectinv/scripts/fem_dataset_check.py; expect ~0.080 / 0.087 / 0.189)."""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths
from pfl.data.real import load_real
from pfl.eval.fem_check import OperatingPoint, real_scan_residuals
from pfl.physics.fem_lib import load_compact

dev = "cuda"
ds = load_compact(os.path.join(paths.data_dir(), "fem_lib_v1.npz"), device=dev)
op = OperatingPoint.from_folds(os.path.join(paths.data_dir(), "fem_folds_v2.csv"))
df = real_scan_residuals(ds, load_real(paths.real_path()), op, dev)
print(len(df), df.groupby("freq_khz").resid.median().round(4).to_dict())
print(df.groupby("shape").resid.median().round(3).to_dict())
