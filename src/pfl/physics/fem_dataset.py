"""Simulated training data from the FEM library (the replacement for the legacy dipole archive).

The FEM maps (reports/fem*/<shape>_W_L_D_delta.npz, written by `ectinv.fem`) are complex
dBz/(mu0 K) on a 129 x 129 grid at five sensor heights, for a set of crack geometries and skin
depths. `FemDataset` keeps them on the device and synthesises measured-like differential maps on
the real 0.78 mm sensor grid for any batch of geometries, with the nuisance parameters of the
measurement drawn per sample:

  skin depth   delta_5k (delta = delta_5k * sqrt(5000 / f)), interpolated linearly in log(delta)
  height       sensor height h, interpolated linearly between solved heights
  head         V = |beta + S| - |beta| with a complex beta (background field), then the legacy
               probe transform (difference along the crack, Step row convention)
  gain         overall multiplicative gain
  shift        sub-pixel sensor-grid translation (mm)
  noise        white noise, relative to the map's standard deviation

`synthesize` uses the solved geometries only. `synthesize_at` / `sensor_at` take continuous
(W, L, D) between solved geometries of the same shape on the regular library grid: linear in W and
D, and along L a tip-aligned blend (each neighbour map is sampled at a warped length coordinate
so its tips sit at +-L/2, then the two are mixed linearly). A plain linear blend in L fails: Bz is
concentrated at the crack tips, and mixing L5 and L15 gives two pairs of tip lobes
(reports/fem_library_check). Everything is differentiable in W, L, D, delta and h; a missing corner
geometry is masked.
"""

from __future__ import annotations

import copy
import glob
import itertools
import json
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .constants import SENSOR_PROBE, SHAPE_TO_IDX
from .forward import probe_transform

Tensor = torch.Tensor


@dataclass
class NuisanceRanges:
    """Per-sample nuisance distributions (uniform unless noted)."""

    # Defaults bracket the leave-one-crack-out FEM fits on the real scans (reports/fm_fem,
    # reports/fem_dataset/check.json): delta_5k ~ 1.98 mm, h ~ 0.63 mm, |beta|/max|S| 11-86,
    # arg(beta) 1.50-1.56 rad (the head works almost as a projection), plus the Al7075 prior.
    delta_5k: tuple = (1.55, 2.15)  # mm
    height: tuple = (0.55, 1.0)  # mm
    beta_rel: tuple = (8.0, 100.0)  # |beta| / max|S| of the sample, log-uniform
    beta_phase: tuple = (1.35, 1.7)  # rad
    gain_log: tuple = (math.log(0.5), math.log(2.0))
    shift_mm: float = 0.8
    noise_rel: tuple = (0.0, 0.08)


TIP_MARGIN_MM = {"Ellipse": 0.5, "Rectangular": 1.5, "Step_R": 1.0, "Step_T": 0.5, "Triangular": 0.0}
"""Tip-zone length (mm) of the L blend, per shape: chosen by leave-one-node-out along L on the
library maps alone (scripts/fem_library_check.py --margins). Rectangular cracks keep their Bz at
the tips (rigid shift), triangular ones spread it along the length (pure stretch)."""


class FemDataset:
    def __init__(self, folders, device="cpu", heights: tuple | None = None, deltas: tuple | None = None,
                 dtype=torch.float32, shapes: tuple | None = None, tip_margin: float | dict | None = None):
        """Load every geometry that has all requested skin depths (default: the most complete grid).

        tip_margin (mm, per shape name or one value): length of the tip zone that the L blend shifts
        rigidly; the inner part of the crack is stretched. Default TIP_MARGIN_MM.
        """
        folders = [folders] if isinstance(folders, str) else list(folders)
        files = sorted(p for f in folders for p in glob.glob(os.path.join(f, "*_delta*.npz")))
        if not files:
            raise FileNotFoundError(f"no FEM maps in {folders}")
        groups: dict[tuple, dict] = {}
        grid = hts = None
        for p in files:
            z = np.load(p, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            c = meta["crack"]
            if shapes is not None and c["shape"] not in shapes:
                continue
            key = (c["shape"], round(float(c["W"]), 3), round(float(c["L"]), 3), round(float(c["D"]), 3))
            groups.setdefault(key, {})[round(float(meta["delta_mm"]), 4)] = p
            if grid is None:
                grid, hts = (z["x"], z["y"]), z["heights"]
        # default: the skin-depth grid of the most complete geometry
        want_d = sorted(deltas) if deltas else sorted(max(groups.values(), key=len))
        want_d = [round(float(d), 4) for d in want_d]
        if len(want_d) < 2:
            raise ValueError("at least two skin depths are needed for interpolation")
        hidx = list(range(len(hts))) if heights is None else [int(np.argmin(np.abs(hts - h))) for h in heights]
        keys = sorted(k for k, g in groups.items() if all(d in g for d in want_d))
        if not keys:
            raise ValueError(f"no geometry has all skin depths {want_d}")
        cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
        maps = np.empty((len(keys), len(want_d), len(hidx), len(grid[0]), len(grid[1])), dtype=np.complex64
                        if dtype == torch.float32 else np.complex128)
        for a, k in enumerate(keys):
            for b, d in enumerate(want_d):
                maps[a, b] = np.load(groups[k][d], allow_pickle=False)["dbz"][hidx]
        self.keys = keys
        self.maps = torch.tensor(maps, dtype=cdt, device=device)  # (G, nd, nh, nx, ny)
        self.deltas = torch.tensor(want_d, dtype=dtype, device=device)
        self.heights = torch.tensor(hts[hidx], dtype=dtype, device=device)
        self.x = torch.tensor(grid[0], dtype=dtype, device=device)
        self.y = torch.tensor(grid[1], dtype=dtype, device=device)
        self.shape_idx = torch.tensor([SHAPE_TO_IDX[k[0]] for k in keys], device=device)
        self.wld = torch.tensor([k[1:] for k in keys], dtype=dtype, device=device)
        self.device, self.dtype = device, dtype
        self.skipped = sorted(set(groups) - set(keys))
        # regular (W, L, D) grid shared by all shapes for the continuous surrogate; -1 = not loaded
        ax = [sorted({k[a] for k in keys}) for a in (1, 2, 3)]
        lut = -np.ones((len(SHAPE_TO_IDX), *map(len, ax)), dtype=np.int64)
        for a, k in enumerate(keys):
            lut[SHAPE_TO_IDX[k[0]], ax[0].index(k[1]), ax[1].index(k[2]), ax[2].index(k[3])] = a
        self.axes = [torch.tensor(v, dtype=dtype, device=device) for v in ax]
        self.lut = torch.tensor(lut, device=device)  # (n_shapes, nW, nL, nD)
        tm = TIP_MARGIN_MM if tip_margin is None else tip_margin
        tm = [tm[n] if isinstance(tm, dict) else tm for n in SHAPE_TO_IDX]
        if max(tm) >= ax[1][0] / 2:
            raise ValueError(f"tip margin {max(tm)} mm must be below half the shortest crack ({ax[1][0]} mm)")
        self.tip_margin = torch.tensor(tm, dtype=dtype, device=device)

    def __len__(self) -> int:
        return len(self.keys)

    # ---------------------------------------------------------------- interpolation helpers
    @staticmethod
    def _bracket(grid: Tensor, v: Tensor, log: bool) -> tuple[Tensor, Tensor]:
        g = torch.log(grid) if log else grid
        vv = torch.log(v) if log else v
        vv = torch.clamp(vv, g[0], g[-1])
        i = torch.clamp(torch.searchsorted(g, vv.contiguous()) - 1, 0, len(g) - 2)
        t = (vv - g[i]) / (g[i + 1] - g[i])
        return i, t

    def planes(self, idx: Tensor, delta: Tensor, h: Tensor) -> Tensor:
        """(B,) geometry indices, skin depths and heights -> complex planes (B, nx, ny)."""
        delta, h = delta.to(self.dtype), h.to(self.dtype)
        i, t = self._bracket(self.deltas, delta, log=True)
        if len(self.heights) > 1:
            j, u = self._bracket(self.heights, h, log=False)
        else:
            j, u = torch.zeros_like(idx), torch.zeros_like(h)
        m = self.maps
        j1 = torch.clamp(j + 1, max=len(self.heights) - 1)
        t_, u_ = t[:, None, None], u[:, None, None]
        return ((1 - t_) * ((1 - u_) * m[idx, i, j] + u_ * m[idx, i, j1])
                + t_ * ((1 - u_) * m[idx, i + 1, j] + u_ * m[idx, i + 1, j1]))

    def _sensor_coords(self, shift: Tensor, probe=SENSOR_PROBE) -> tuple[Tensor, Tensor]:
        """Sensor positions in the crack frame (B, n, n) for a per-sample shift (mm)."""
        shift = shift.to(self.dtype)
        s = torch.linspace(-probe.extent, probe.extent, probe.n_points, device=shift.device, dtype=self.dtype)
        GX, GY = torch.meshgrid(s, s, indexing="ij")
        return GX[None] + shift[:, 0, None, None], GY[None] + shift[:, 1, None, None]

    def _sample(self, planes: Tensor, gx: Tensor, gy: Tensor) -> Tensor:
        """Bilinear sampling of (B, nx, ny) complex planes at (B, n, n) positions (x rows, y columns)."""
        nx = 2 * (gx - self.x[0]) / (self.x[-1] - self.x[0]) - 1
        ny = 2 * (gy - self.y[0]) / (self.y[-1] - self.y[0]) - 1
        grid = torch.stack([ny, nx], dim=-1)  # grid_sample: (x=cols, y=rows)
        img = torch.stack([planes.real, planes.imag], dim=1)
        out = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return torch.complex(out[:, 0], out[:, 1])

    def sample_sensor(self, planes: Tensor, shift: Tensor, probe=SENSOR_PROBE) -> Tensor:
        """Bilinear sampling of (B, nx, ny) complex planes at the sensor grid + per-sample shift (mm)."""
        return self._sample(planes, *self._sensor_coords(shift, probe))

    @staticmethod
    def length_warp(y: Tensor, L: Tensor, L_to: Tensor, margin: Tensor) -> Tensor:
        """Length coordinate y (B, n, n) of a crack of length L -> the matching one for length L_to.

        |y| <= L/2 - margin is stretched onto |y| <= L_to/2 - margin; beyond, y moves with the tip.
        """
        a = (L / 2 - margin)[:, None, None]
        a_to = (L_to / 2 - margin)[:, None, None]
        ay = y.abs()
        return torch.where(ay <= a, y * (a_to / a), torch.sign(y) * (ay - a + a_to))

    def sensor_at(self, shape_idx: Tensor, wld: Tensor, delta: Tensor, h: Tensor, shift: Tensor,
                  probe=SENSOR_PROBE) -> tuple[Tensor, Tensor]:
        """Continuous geometry: (B,) shape indices and (B, 3) W, L, D -> complex sensor fields (B, n, n).

        Linear in W and D, tip-aligned in L (see the module docstring); clamped to the grid. The mask is
        False where a corner with non-zero weight is missing from the library.
        """
        wld = wld.to(self.dtype)
        br = []
        for a, g in enumerate(self.axes):
            if len(g) == 1:
                z = torch.zeros(len(wld), dtype=torch.long, device=wld.device)
                br.append((z, z, torch.zeros_like(wld[:, a])))
            else:
                i, t = self._bracket(g, wld[:, a], log=False)
                br.append((i, i + 1, t))
        L = torch.clamp(wld[:, 1], self.axes[1][0], self.axes[1][-1])
        gx, gy = self._sensor_coords(shift, probe)
        margin = self.tip_margin[shape_idx]
        out = torch.zeros(1, dtype=self.maps.dtype, device=wld.device)
        valid = torch.ones(len(wld), dtype=torch.bool, device=wld.device)
        for cl in (0, 1):
            wl = br[1][2] if cl else 1 - br[1][2]
            P = torch.zeros(1, dtype=self.maps.dtype, device=wld.device)
            for cw, cd in itertools.product((0, 1), repeat=2):
                w = (br[0][2] if cw else 1 - br[0][2]) * (br[2][2] if cd else 1 - br[2][2])
                g = self.lut[shape_idx, br[0][cw], br[1][cl], br[2][cd]]
                miss = g < 0
                valid &= ~(miss & (w * wl != 0))
                w = torch.where(miss, torch.zeros_like(w), w)
                P = P + w[:, None, None] * self.planes(g.clamp_min(0), delta, h)
            gy_c = self.length_warp(gy, L, self.axes[1][br[1][cl]], margin)
            out = out + wl[:, None, None] * self._sample(P, gx, gy_c)
        return out, valid

    def subgrid(self, axis: int, keep) -> "FemDataset":
        """View on a coarser (W, L, D) grid sharing the maps (axis 0/1/2 = W/L/D), for leave-one-node-out."""
        v = copy.copy(self)
        keep = torch.as_tensor(keep, device=self.lut.device)
        v.axes = list(self.axes)
        v.axes[axis] = self.axes[axis][keep]
        v.lut = self.lut.index_select(axis + 1, keep)
        return v

    # ---------------------------------------------------------------- synthesis
    def synthesize(self, idx: Tensor, freq: Tensor, delta_5k: Tensor, h: Tensor, beta: Tensor, gain: Tensor,
                   shift: Tensor, noise_rel: Tensor | None = None, gen: torch.Generator | None = None,
                   beta_relative: bool = True) -> Tensor:
        """Measured-like differential maps (B, 32, 32) for the given nuisance values.

        beta_relative=True: the background is beta * max|S| of each sample, so one setting works
        across crack sizes. False: beta is in the FEM map units (as fitted by the calibration).
        """
        delta = delta_5k * torch.sqrt(5000.0 / freq)
        S = self.sample_sensor(self.planes(idx, delta, h), shift)
        return self.measure(S, self.shape_idx[idx], beta, gain, noise_rel, gen, beta_relative)

    def synthesize_at(self, shape_idx: Tensor, wld: Tensor, freq: Tensor, delta_5k: Tensor, h: Tensor,
                      beta: Tensor, gain: Tensor, shift: Tensor, noise_rel: Tensor | None = None,
                      gen: torch.Generator | None = None, beta_relative: bool = True) -> tuple[Tensor, Tensor]:
        """synthesize() at continuous geometries (see sensor_at); returns the maps and the validity mask."""
        delta = delta_5k * torch.sqrt(5000.0 / freq)
        S, valid = self.sensor_at(shape_idx, wld, delta, h, shift)
        return self.measure(S, shape_idx, beta, gain, noise_rel, gen, beta_relative), valid

    def measure(self, S: Tensor, shape_idx: Tensor, beta: Tensor, gain: Tensor, noise_rel: Tensor | None = None,
                gen: torch.Generator | None = None, beta_relative: bool = True) -> Tensor:
        """Measurement head on sampled complex fields S (B, 32, 32): background, RMS, differential, gain, noise."""
        scale = S.abs().amax(dim=(-2, -1)).clamp_min(1e-30) if beta_relative else torch.ones_like(S.real[:, 0, 0])
        b = (beta * scale)[:, None, None]
        v = (b + S).abs() - b.abs()
        x = gain[:, None, None] * probe_transform(v, shape_idx)
        if noise_rel is not None:
            sd = x.std(dim=(-2, -1), keepdim=True)
            noise = torch.randn(x.shape, generator=gen, device="cpu").to(x.device) if gen is not None else torch.randn_like(x)
            x = x + noise_rel[:, None, None] * sd * noise
        return x

    def random_nuisance(self, n: int, freqs=(5000.0, 10000.0, 20000.0), r: NuisanceRanges | None = None,
                        gen: torch.Generator | None = None) -> dict:
        r = r or NuisanceRanges()
        dev = self.device

        def u(lo, hi, size=(n,)):
            return lo + (hi - lo) * torch.rand(size, generator=gen, device="cpu").to(dev)

        f = torch.tensor(freqs, device=dev)[torch.randint(len(freqs), (n,), generator=gen, device="cpu").to(dev)]
        mag = torch.exp(u(math.log(r.beta_rel[0]), math.log(r.beta_rel[1])))
        beta = torch.polar(mag, u(*r.beta_phase))
        return {"freq": f, "delta_5k": u(*r.delta_5k), "h": u(*r.height), "beta": beta,
                "gain": torch.exp(u(*r.gain_log)), "shift": u(-r.shift_mm, r.shift_mm, (n, 2)),
                "noise_rel": u(*r.noise_rel)}

    def random_batch(self, idx: Tensor, r: NuisanceRanges | None = None, gen: torch.Generator | None = None):
        nu = self.random_nuisance(len(idx), r=r, gen=gen)
        maps = self.synthesize(idx, nu["freq"], nu["delta_5k"], nu["h"], nu["beta"], nu["gain"], nu["shift"],
                               nu["noise_rel"], gen=gen)
        return maps, self.shape_idx[idx], self.wld[idx], nu
