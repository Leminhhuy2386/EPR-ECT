"""Forward-model tests: golden maps from the legacy archive, probe transform parity, gradients."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from pfl import paths
from pfl.physics.constants import DEFAULT_PROBE, SHAPES, skin_depth_mm
from pfl.physics.forward import (gradient_magnitude, probe_transform, simulate_raw,
                                    simulate_raw_mixed)

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "golden_maps.npz")
# Ellipse maps at D = 0.62 / 0.72 mm differ from the archive by up to ~3e-5 relative
# (deterministic, same in float32 and float64); every other shape matches to ~1e-6.
REL_TOL = {"Ellipse": 5e-5}
DEFAULT_REL_TOL = 5e-6


@pytest.fixture(scope="module")
def golden():
    return np.load(FIXTURE)


@pytest.mark.parametrize("shape", SHAPES)
def test_golden_maps(golden, shape):
    k = SHAPES.index(shape)
    sel = golden["shape_idx"] == k
    ref = golden["raw_hz"][sel]
    wld = torch.tensor(golden["wld"][sel], dtype=torch.float64)
    out = simulate_raw(shape, wld).numpy()
    scale = np.abs(ref).max(axis=(1, 2), keepdims=True)
    tol = 1e-8 + REL_TOL.get(shape, DEFAULT_REL_TOL) * scale
    assert np.all(np.abs(out - ref) <= tol), np.max(np.abs(out - ref) / scale)


def test_mixed_batch_matches_per_shape(golden):
    idx = torch.tensor(golden["shape_idx"])
    wld = torch.tensor(golden["wld"], dtype=torch.float64)
    mixed = simulate_raw_mixed(idx, wld)
    for k, name in enumerate(SHAPES):
        sel = idx == k
        assert torch.allclose(mixed[sel], simulate_raw(name, wld[sel]))


def _legacy_transform(raw: np.ndarray, is_step: bool) -> np.ndarray:
    """Verbatim logic of legacy shared/library_functions.py::Load_Data_With_Labels."""
    rotated = np.rot90(raw, 2)
    rotated = np.diff(rotated)
    if is_step:
        d1 = np.zeros((32, 31))
        for i in range(32):
            d1[i] = rotated[i][::-1]
        rotated = d1
    return np.column_stack([rotated, rotated[:, -1:]])


def test_probe_transform_matches_legacy(golden):
    raw = golden["raw_hz"]
    idx = golden["shape_idx"]
    out = probe_transform(torch.tensor(raw), torch.tensor(idx)).numpy()
    for i in range(len(raw)):
        ref = _legacy_transform(raw[i], SHAPES[idx[i]] in ("Step_R", "Step_T"))
        np.testing.assert_allclose(out[i], ref, rtol=0, atol=1e-15)


def test_gradient_magnitude_matches_numpy(golden):
    x = golden["raw_hz"][:5]
    gy = np.gradient(x, axis=1)
    gx = np.gradient(x, axis=2)
    ref = np.sqrt(gx ** 2 + gy ** 2)
    np.testing.assert_allclose(gradient_magnitude(torch.tensor(x)).numpy(), ref, rtol=0, atol=1e-15)


def test_skin_depth_values():
    assert skin_depth_mm(5000) == pytest.approx(1.195, abs=1e-3)
    assert skin_depth_mm(10000) == pytest.approx(0.845, abs=1e-3)
    assert skin_depth_mm(20000) == pytest.approx(0.598, abs=1e-3)
    assert DEFAULT_PROBE.amplitude == pytest.approx(0.085 / (4 * np.pi) * 1.5 * 0.01 * 3981)


@pytest.mark.parametrize("shape", SHAPES)
def test_gradients_flow_to_parameters(shape):
    wld = torch.tensor([[0.7, 10.0, 2.0]], dtype=torch.float64, requires_grad=True)
    simulate_raw(shape, wld).pow(2).sum().backward()
    g = wld.grad[0]
    assert torch.isfinite(g).all() and (g != 0).all(), g


def test_gradcheck_rectangular():
    wld = torch.tensor([[0.7, 8.0, 1.5]], dtype=torch.float64, requires_grad=True)
    f = lambda p: simulate_raw("Rectangular", p)[..., 10:20, 10:20].sum()  # noqa: E731
    assert torch.autograd.gradcheck(f, (wld,), eps=1e-6, atol=1e-6)


@pytest.mark.slow
def test_full_archive_ellipse_and_triangular():
    """Every map of the frozen dataset for the two shapes with the most complex quadrature."""
    path = paths.sim_path()
    if not os.path.exists(path):
        pytest.skip("frozen dataset not built")
    from pfl.data.sim import load_sim
    sim = load_sim(path)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for shape in ("Ellipse", "Triangular"):
        sel = sim.shape_idx == SHAPES.index(shape)
        ref = sim.raw_hz[sel]
        out = simulate_raw(shape, torch.tensor(sim.wld[sel], dtype=torch.float32, device=dev), chunk=64)
        out = out.double().cpu().numpy()
        scale = np.abs(ref).max(axis=(1, 2), keepdims=True)
        assert np.all(np.abs(out - ref) <= 1e-8 + REL_TOL.get(shape, DEFAULT_REL_TOL) * 2 * scale)
