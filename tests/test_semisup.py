"""Checks of the label-efficient training code: the physics term is label-free and exact at the truth."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pfl.losses.physics import normalised_residual
from pfl.semisup import GRID_TS, SimCfg, load_sim_data, physics_loss


@pytest.fixture(scope="module")
def D():
    return load_sim_data(SimCfg(percent=1.0), torch.device("cpu"))


def test_splits_disjoint(D):
    s = D.split
    for a, b in [(s.train, s.unlabeled), (s.train, s.test), (s.unlabeled, s.test), (s.val, s.test)]:
        assert not np.intersect1d(a, b).size


def test_surrogate_exact_on_grid(D):
    idx = torch.tensor(D.split.test[:64])
    sim = D.surrogate(D.y_cls[idx], torch.tensor(D.wld[idx.numpy()], dtype=torch.float32))
    r = normalised_residual(D.ch0[idx], sim, gain_mode="fixed", use_mask=False)
    assert float(r.max()) < 1e-6


class Oracle(torch.nn.Module):
    """Returns the true class (confidently) and the true sizes for every class head."""

    def __init__(self, y_cls, y_norm):
        super().__init__()
        self.y_cls, self.y_norm = y_cls, y_norm

    def forward(self, x):
        b = len(self.y_cls)
        logits = torch.full((b, 5), -30.0)
        logits[torch.arange(b), self.y_cls] = 30.0
        return logits, self.y_norm[:, None].expand(b, 5, 3).clone()


def test_physics_loss_zero_at_truth_and_large_when_wrong(D):
    idx = torch.tensor(D.split.unlabeled[:64])
    ok, _ = physics_loss(Oracle(D.y_cls[idx], D.y_norm[idx]), D.X[idx], D.ch0[idx], D, prior_kl=0.0)
    wrong, _ = physics_loss(Oracle((D.y_cls[idx] + 1) % 5, torch.flip(D.y_norm[idx], [0])), D.X[idx], D.ch0[idx], D, 0.0)
    assert float(ok) < 1e-6
    assert float(wrong) > 0.1


def test_grid_scaler_spans_grid():
    lo, hi = GRID_TS.inverse(np.zeros(3)), GRID_TS.inverse(np.ones(3))
    assert np.allclose(lo, [0.3, 2.0, 0.1]) and np.allclose(hi, [1.5, 20.0, 3.0])
