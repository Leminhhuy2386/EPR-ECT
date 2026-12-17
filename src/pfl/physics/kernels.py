"""Batched port of the legacy semi-analytical crack-field kernels (`shared/geometry/*.py`).

Each `sigma_<shape>` returns the un-scaled field sum S with shape (B, Nx, Ny); the raw
simulated map is `H = A * S` with `A = csi / (4 pi) * K * I * G` (ProbeConstants.amplitude).

The integrals are 2-D trapezoid rules over the crack faces, exactly as in the legacy code,
including its quirks (they are what generated the synthetic archive):
- Rectangular end walls use `X - XX/2` instead of `X - XX`.
- Triangular uses 41 x 41 nodes; all other faces use 21 x 21.
- Step_T's sloped face sets the source y-coordinate equal to its z-coordinate.

Tensors: crack parameters `w, l, d` are (B,), the evaluation grid `X, Y` is (Nx, Ny), and
node arrays are laid out as (B, m+1, n+1, 1, 1) so that integrands broadcast to
(B, m+1, n+1, Nx, Ny) and are summed over the node axes.
"""

from __future__ import annotations

import torch

Tensor = torch.Tensor


def _lin(start: Tensor, end: Tensor, steps: int) -> Tensor:
    """Batched linspace that keeps gradients to start/end: (B,) -> (B, steps)."""
    t = torch.linspace(0.0, 1.0, steps, device=start.device, dtype=start.dtype)
    return start[:, None] + (end - start)[:, None] * t[None, :]


def _trapz_weights(m: int, n: int, ref: Tensor) -> Tensor:
    w = torch.ones((m + 1, n + 1), device=ref.device, dtype=ref.dtype)
    w[0, :] *= 0.5
    w[-1, :] *= 0.5
    w[:, 0] *= 0.5
    w[:, -1] *= 0.5
    return w[None, :, :, None, None]


def _nodes(u: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    """Outer grid of two (B, m+1) and (B, n+1) node vectors -> (B, m+1, n+1, 1, 1) each."""
    uu = u[:, :, None].expand(-1, -1, v.shape[1])
    vv = v[:, None, :].expand(-1, u.shape[1], -1)
    return uu[..., None, None], vv[..., None, None]


def _b(x: Tensor) -> Tensor:
    """(B,) -> (B, 1, 1, 1, 1) for broadcasting against node/grid axes."""
    return x[:, None, None, None, None]


def _grid(X: Tensor, Y: Tensor) -> tuple[Tensor, Tensor]:
    return X[None, None, None], Y[None, None, None]


def _rect_box(x0: Tensor, x1: Tensor, z0: Tensor, z1: Tensor, m: int, n: int):
    """Nodes and step sizes of a rectangle [x0,x1] x [z0,z1] (legacy `generic_integration`)."""
    xx, zz = _nodes(_lin(x0, x1, m + 1), _lin(z0, z1, n + 1))
    k = _b((x1 - x0) / m)
    h = _b((z1 - z0) / n)
    return xx, zz, k, h


def _r3(dx2: Tensor, dy2: Tensor, dz2: Tensor) -> Tensor:
    return (dx2 + dy2 + dz2) ** 1.5


# --------------------------------------------------------------------------- Rectangular
def sigma_rectangular(w, l, d, delta, z, X, Y, m=20, n=20) -> Tensor:
    Xg, Yg = _grid(X, Y)
    W = _trapz_weights(m, n, w)
    bw, bl, bd = _b(w), _b(l), _b(d)
    zero = torch.zeros_like(w)

    # End walls (legacy InteR_map_torch). The X - XX/2 term is kept on purpose.
    xx, zz, k, h = _rect_box(-w / 2, w / 2, -d, zero, m, n)
    F = torch.exp(zz / delta) * (z - zz) * (
        1.0 / _r3((Xg - xx / 2) ** 2, (Yg + bl / 2) ** 2, (z - zz) ** 2)
        - 1.0 / _r3((Xg - xx / 2) ** 2, (Yg - bl / 2) ** 2, (z - zz) ** 2))
    t1 = (k * h * W * F).sum(dim=(1, 2))

    def side(y0, y1, factor):
        yy, zz2, k2, h2 = _rect_box(y0, y1, -d, zero, m, n)
        G = torch.exp(zz2 / delta) * (z - zz2) * factor(yy) * (
            1.0 / _r3((Xg + bw / 2) ** 2, (Yg - yy) ** 2, (z - zz2) ** 2)
            + 1.0 / _r3((Xg - bw / 2) ** 2, (Yg - yy) ** 2, (z - zz2) ** 2))
        return (k2 * h2 * W * G).sum(dim=(1, 2))

    t2 = side(-l / 2, -l / 2 + d, lambda yy: (-yy - bl / 2 + bd) / bd)  # InteR_add1_map_torch
    t3 = side(l / 2 - d, l / 2, lambda yy: (yy - bl / 2 + bd) / bd)  # InteR_add2_map_torch
    return t1 + t2 - t3


# --------------------------------------------------------------------------- Ellipse
def sigma_ellipse(w, l, d, delta, z, X, Y, m=20, n=20) -> Tensor:
    Xg, Yg = _grid(X, Y)
    W = _trapz_weights(m, n, w)
    bw, bl, bd = _b(w), _b(l), _b(d)
    zero = torch.zeros_like(w)

    # Curved end faces (InteE_map_torch).
    xx, zz, k, h = _rect_box(-w / 2, w / 2, -d, zero, m, n)
    yy = (bl / 2) * torch.sqrt(torch.clamp(1.0 - (zz / bd) ** 2, min=1e-8))
    F = torch.exp(zz / delta) * (z - zz) * (
        1.0 / _r3((Xg - xx) ** 2, (Yg + yy) ** 2, (z - zz) ** 2)
        - 1.0 / _r3((Xg - xx) ** 2, (Yg - yy) ** 2, (z - zz) ** 2))
    t1 = (k * h * W * F).sum(dim=(1, 2))

    t = torch.linspace(0.0, 1.0, n + 1, device=w.device, dtype=w.dtype)

    def side(y0, y1, sign):
        y_lin = _lin(y0, y1, m + 1)  # (B, m+1)
        c_depth = -d[:, None] * torch.sqrt(torch.clamp(1.0 - (2.0 * y_lin / l[:, None]) ** 2, min=1e-8))
        z_src = c_depth[:, :, None] + (0.0 - c_depth[:, :, None]) * t[None, None, :]  # (B, m+1, n+1)
        y_src = y_lin[:, :, None].expand_as(z_src)
        hh = ((0.0 - c_depth) / n)[:, :, None, None, None]
        YY, ZZ = y_src[..., None, None], z_src[..., None, None]
        tang = sign * YY * (2.0 * bd / bl) ** 2 / (ZZ - 1e-12)
        G = (tang / torch.sqrt(1.0 + tang ** 2) * torch.exp(ZZ / delta) * (z - ZZ)
             * (-sign * 2.0 * YY / bl)
             * (1.0 / _r3((Xg + bw / 2) ** 2, (Yg - YY) ** 2, (z - ZZ) ** 2)
                + 1.0 / _r3((Xg - bw / 2) ** 2, (Yg - YY) ** 2, (z - ZZ) ** 2)))
        dy = _b((y1 - y0) / m)
        return (W * G * hh).sum(dim=(1, 2)) * dy[:, 0, 0]

    t2 = side(-l / 2, zero, 1.0)  # InteE_add1_map_torch
    t3 = side(zero, l / 2, -1.0)  # InteE_add2_map_torch
    return t1 + t2 - t3


# --------------------------------------------------------------------------- Triangular
def sigma_triangular(w, l, d, delta, z, X, Y, m=40, n=40) -> Tensor:
    Xg, Yg = _grid(X, Y)
    W = _trapz_weights(m, n, w)
    bw, bl, bd = _b(w), _b(l), _b(d)
    zero = torch.zeros_like(w)

    # Sloped end faces (calT_torch / InteT_map_torch).
    xx, zz, k, h = _rect_box(-w / 2, w / 2, -d, zero, m, n)
    a1 = torch.clamp((Xg - xx) ** 2 + (Yg + bl / 2 / bd * zz + bl / 2) ** 2 + (z - zz) ** 2, min=1e-12)
    a2 = torch.clamp((Xg - xx) ** 2 + (Yg - bl / 2 / bd * zz - bl / 2) ** 2 + (z - zz) ** 2, min=1e-12)
    F = torch.exp(zz / delta) * (z - zz) * (1.0 / a1 ** 1.5 - 1.0 / a2 ** 1.5)
    t_main = (h * k * W * F).sum(dim=(1, 2))

    sinalfa = d / torch.sqrt(d ** 2 + (l / 2) ** 2)
    t = torch.linspace(0.0, 1.0, n + 1, device=w.device, dtype=w.dtype)

    def side(y0, y1, slope_sign, factor_sign):
        y1d = _lin(y0, y1, m + 1)  # (B, m+1)
        c1d = slope_sign * y1d * 2 * d[:, None] / l[:, None] - d[:, None]
        h1d = (0.0 - c1d) / n
        ZZ = (c1d[:, :, None] + (0.0 - c1d)[:, :, None] * t[None, None, :])[..., None, None]
        YY = y1d[:, :, None].expand(-1, -1, n + 1)[..., None, None]
        b1 = torch.clamp((Xg + bw / 2) ** 2 + (Yg - YY) ** 2 + (z - ZZ) ** 2, min=1e-12)
        b2 = torch.clamp((Xg - bw / 2) ** 2 + (Yg - YY) ** 2 + (z - ZZ) ** 2, min=1e-12)
        G = (factor_sign * 2 * YY / bl) * torch.exp(ZZ / delta) * (z - ZZ) * (1.0 / b1 ** 1.5 + 1.0 / b2 ** 1.5)
        k2 = (y1 - y0) / m
        integral = (G * W * h1d[:, :, None, None, None]).sum(dim=(1, 2)) * k2[:, None, None]
        return sinalfa[:, None, None] * integral

    t_add3 = side(-l / 2, zero, -1.0, -1.0)  # InteT_add3_map_torch
    t_add4 = side(zero, l / 2, 1.0, 1.0)  # InteT_add4_map_torch
    return t_main + t_add3 - t_add4


# --------------------------------------------------------------------------- Steps
def _step_common(w, l, d, delta, z, Xg, Yg, W, m, n):
    """v1 + v2 - v5 - v6, shared by Step_R and Step_T (legacy calSR1/2/5/6)."""
    bw, bl, bd = _b(w), _b(l), _b(d)
    zero = torch.zeros_like(w)

    def end(x0, x1, z0, z1, y_off):
        xx, zz, k, h = _rect_box(x0, x1, z0, z1, m, n)
        F = torch.exp(zz / delta) * (z - zz) / _r3((Xg - xx) ** 2, (Yg + y_off) ** 2, (z - zz) ** 2)
        return (k * h * W * F).sum(dim=(1, 2))

    def side(y0, y1, z0, z1, factor):
        yy, zz, k, h = _rect_box(y0, y1, z0, z1, m, n)
        F = torch.exp(zz / delta) * (z - zz) * factor(yy) * (
            1.0 / _r3((Xg + bw / 2) ** 2, (Yg - yy) ** 2, (z - zz) ** 2)
            + 1.0 / _r3((Xg - bw / 2) ** 2, (Yg - yy) ** 2, (z - zz) ** 2))
        return (k * h * W * F).sum(dim=(1, 2))

    v1 = end(-w / 2, w / 2, -d / 2, zero, bl / 2)
    v2 = side(-l / 2, (-l + d) / 2, -d / 2, zero, lambda yy: (-2 * yy - bl + bd) / bd)
    v5 = end(-w / 2, w / 2, -d, zero, -bl / 2)
    v6 = side(l / 2 - d, l / 2, -d, zero, lambda yy: (yy - bl / 2 + bd) / bd)
    return v1 + v2 - v5 - v6, end, side


def sigma_step_r(w, l, d, delta, z, X, Y, m=20, n=20) -> Tensor:
    Xg, Yg = _grid(X, Y)
    W = _trapz_weights(m, n, w)
    base, end, side = _step_common(w, l, d, delta, z, Xg, Yg, W, m, n)
    zero = torch.zeros_like(w)
    v3 = end(-w / 2, w / 2, -d, -d / 2, 0.0)  # calSR3
    v4 = side(zero, d / 2, -d, -d / 2, lambda yy: (-2 * yy + _b(d)) / _b(d))  # calSR4
    return base + v3 + v4


def sigma_step_t(w, l, d, delta, z, X, Y, m=20, n=20) -> Tensor:
    Xg, Yg = _grid(X, Y)
    W = _trapz_weights(m, n, w)
    base, _, _ = _step_common(w, l, d, delta, z, Xg, Yg, W, m, n)
    bw, bl, bd = _b(w), _b(l), _b(d)
    zero = torch.zeros_like(w)

    # Sloped step face (legacy InteT_add3_gpu called with Y - L/6, lc' = 2L/3, dc' = D/2).
    lc, dc = 2 * l / 3, d / 2
    x_vec = _lin(-lc / 2, zero, m + 1)
    c_vec = -x_vec * 2 * dc[:, None] / lc[:, None] - dc[:, None]
    h_vec = (0.0 - c_vec) / n
    t = torch.linspace(0.0, 1.0, n + 1, device=w.device, dtype=w.dtype)
    yy = c_vec[:, :, None] + t[None, None, :] * h_vec[:, :, None]
    YY = yy[..., None, None]
    ZZ = YY  # legacy quirk: zz = yy
    Ys = Yg - bl / 6
    blc = _b(lc)
    G = (-2 * YY / blc) * torch.exp(ZZ / delta) * (z - ZZ) * (
        1.0 / _r3((Xg + bw / 2) ** 2, (Ys - YY) ** 2, (z - ZZ) ** 2)
        + 1.0 / _r3((Xg - bw / 2) ** 2, (Ys - YY) ** 2, (z - ZZ) ** 2))
    integral = (W * G * h_vec[:, :, None, None, None]).sum(dim=(1, 2)) * (lc / 2 / m)[:, None, None]
    sinalfa = dc / torch.sqrt(dc ** 2 + (lc / 2) ** 2)
    v_add3 = sinalfa[:, None, None] * integral

    # calTST over [-W/2, W/2] x [-D, 0].
    xx, zz, k, h = _rect_box(-w / 2, w / 2, -d, zero, m, n)
    F = torch.exp(zz / delta) * (z - zz) / _r3(
        (Xg - xx) ** 2, (Yg + bl / 3 / bd * zz + bl / 3) ** 2, (z - zz) ** 2)
    v_tst = (k * h * W * F).sum(dim=(1, 2))
    return base + v_add3 + v_tst


SIGMA_BY_SHAPE = {
    "Ellipse": sigma_ellipse,
    "Rectangular": sigma_rectangular,
    "Step_R": sigma_step_r,
    "Step_T": sigma_step_t,
    "Triangular": sigma_triangular,
}
