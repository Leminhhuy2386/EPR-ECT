"""Physical and probe constants of the simulated ECT set-up.

Values are taken from the header of every file in the legacy synthetic archive
(`Crack_Shape_Images/*.csv`, row 2): N, lift-off, Csi, K, I, f, sigma, mu, G, Res.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Class order of the legacy code (alphabetical, `np.unique` of the shape names).
# Keep it: legacy checkpoints and label files use these indices.
SHAPES: tuple[str, ...] = ("Ellipse", "Rectangular", "Step_R", "Step_T", "Triangular")
SHAPE_TO_IDX = {name: i for i, name in enumerate(SHAPES)}

# Ranges of the simulated full-factorial grid (mm).
W_RANGE = (0.3, 1.5)
L_RANGE = (2.0, 20.0)
D_RANGE = (0.1, 3.0)
GRID_COUNTS = (12, 19, 29)  # number of W, L, D values on the grid


@dataclass(frozen=True)
class ProbeConstants:
    """Constants of the semi-analytical forward model.

    `csi`, `k`, `i_exc` and `gain` are the overall scale factors of the legacy model; together
    they only set the amplitude of the simulated map.
    """

    n_half: int = 16  # grid is 2*n_half points per axis
    res: float = 0.78  # mm; grid spans [-n_half*res, n_half*res] (pitch = 2*n_half*res/(2*n_half-1))
    lift_off: float = 1.0  # mm
    csi: float = 0.085
    k: float = 1.5
    i_exc: float = 0.01
    freq: float = 5000.0  # Hz
    sigma: float = 35461000.0  # S/m
    mu: float = 1.2566e-06  # H/m
    gain: float = 3981.0

    @property
    def n_points(self) -> int:
        return 2 * self.n_half

    @property
    def extent(self) -> float:
        return self.n_half * self.res

    @property
    def amplitude(self) -> float:
        """Overall factor csi/(4 pi) * K * I * G applied to the raw kernels."""
        return self.csi / (4.0 * math.pi) * self.k * self.i_exc * self.gain

    def skin_depth_mm(self, freq: float | None = None) -> float:
        return skin_depth_mm(self.freq if freq is None else freq, self.sigma, self.mu)


def skin_depth_mm(freq: float, sigma: float = 35461000.0, mu: float = 1.2566e-06) -> float:
    """Standard skin depth 1/sqrt(pi f mu sigma), in mm."""
    return 1.0 / math.sqrt(math.pi * freq * mu * sigma) * 1000.0


DEFAULT_PROBE = ProbeConstants()
# The legacy grid spans +-12.48 mm with 32 points (pitch 0.805 mm). The real Hall-sensor array has a
# 0.78 mm pitch (Le et al. 2013), i.e. sensor centres at +-12.09 mm. Use SENSOR_PROBE whenever a
# model is compared with measured maps; DEFAULT_PROBE stays for the legacy archive and its tests.
SENSOR_PROBE = ProbeConstants(res=0.78 * 31 / 32)
