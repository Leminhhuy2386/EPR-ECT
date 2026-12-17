"""FEM sim2real pipeline: compact library, synthesis, label-free physics term, fold calibration."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from pfl import paths
from pfl.fem_finetune import fold_calibration, model_maps, roi_centred
from pfl.fem_train import BOX_TS, fem_physics_loss, synthesise_pool
from pfl.physics.fem_lib import load_compact

LIB = os.path.join(paths.data_dir(), "fem_lib_v1.npz")
pytestmark = pytest.mark.skipif(not os.path.exists(LIB), reason="needs data/fem_lib_v1.npz (scripts/make_fem_compact.py)")


@pytest.fixture(scope="module")
def ds():
    return load_compact(LIB, device="cpu")


def test_compact_library_is_full_grid(ds):
    assert len(ds) == 800 and tuple(ds.lut.shape) == (5, 5, 4, 8)
    assert int(ds.lut.min()) >= 0


class Oracle(torch.nn.Module):
    def __init__(self, cls, wld):
        super().__init__()
        self.cls, self.wn = cls, torch.tensor(BOX_TS.transform(wld.double().numpy()), dtype=torch.float32)

    def forward(self, x):
        b = len(self.cls)
        lg = torch.full((b, 5), -30.0)
        lg[torch.arange(b), self.cls] = 30.0
        return lg, self.wn[:, None].expand(b, 5, 3).clone()


def test_fem_physics_zero_at_truth(ds):
    gen = torch.Generator().manual_seed(0)
    P = synthesise_pool(ds, 16, gen, torch.device("cpu"))
    j = torch.arange(16)
    ok, _ = fem_physics_loss(Oracle(P["shape"], P["wld"]), torch.zeros(16, 3, 32, 32), P["clean"], ds, P, j, 0.0)
    bad, _ = fem_physics_loss(Oracle((P["shape"] + 1) % 5, torch.flip(P["wld"], [0])), torch.zeros(16, 3, 32, 32),
                              P["clean"], ds, P, j, 0.0)
    assert float(ok) < 1e-5
    assert float(bad) > 0.05


def test_fold_calibration_explains_a_real_scan(ds):
    """Crack 1 (Rectangular W0.7 L10 D1) at 5 kHz with the fold-1 calibration: ROI 1 - R^2 well below 0.3."""
    from pfl.data.real import load_real
    r = load_real(paths.real_path())
    i = int(np.where((r.crack_id == 1) & (r.freq == 5000.0))[0][0])
    cal = fold_calibration(1)
    m = model_maps(ds, torch.tensor([1]), torch.tensor([[0.7, 10.0, 1.0]]), torch.tensor([5000.0]), cal)
    y = roi_centred(torch.tensor(r.maps[i], dtype=torch.float32)[None] / cal["gain"][5000.0])
    best = min(float((((y - roi_centred(torch.roll(m, (a, b), (-2, -1)))) ** 2).sum() / (y ** 2).sum()))
               for a in (-1, 0, 1) for b in (-1, 0, 1))
    assert best < 0.3
