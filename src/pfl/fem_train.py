"""Sim2real pretraining on maps synthesised from the calibrated FEM library (reports/04_du_lieu/prereg_sim2real.md).

Every simulated sample has a continuous geometry (shape, W, L, D) inside the FEM library box and
its own measurement model, drawn from the pre-registered domain-randomisation ranges:
frequency, skin depth, sensor height, complex background beta, gain, sensor shift and noise.
The clean map (no noise) is kept for the physics residual; the network sees the noisy map.

Arms (same network, optimiser, schedule, steps and labelled set):
  sup       supervised loss on the labelled maps only
  pinn_aug  + physics consistency on unlabelled maps: for every class k the FEM forward model at
            the k-th predicted size, with that map's measurement model, must reproduce the clean
            map; loss = E_p[1 - R^2] + prior KL. No label enters the term.

One network serves 5, 10 and 20 kHz: the input channels are the map, its gradient magnitude and a
constant log2(f / 5 kHz) channel.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import paths
from .data.features import ChannelScaler, FeatureConfig, TargetScaler, two_channel
from .eval.metrics import classification, regression
from .losses.physics import normalised_residual
from .models.cnn import MultitaskCNN
from .physics.constants import SHAPES
from .physics.fem_dataset import FemDataset
from .physics.fem_lib import load_compact
from .physics.measurement import shift_maps
from .semisup import lr_at, pick_device

Tensor = torch.Tensor
FREQS = (5000.0, 10000.0, 20000.0)
BOX_LO, BOX_HI = (0.3, 5.0, 0.25), (1.5, 20.0, 3.5)
BOX_TS = TargetScaler(np.array(BOX_LO), np.array(BOX_HI))
FCFG = FeatureConfig("parity", border_null=True, smooth_sigma=0.0)


@dataclass
class Nuisance:
    """Pre-registered domain-randomisation ranges (uniform unless noted)."""

    delta_5k: tuple = (1.85, 2.10)
    height: tuple = (0.55, 0.75)
    beta_rel: tuple = (8.0, 100.0)  # log-uniform, |beta| / max|S|
    beta_phase: tuple = (1.40, 1.65)
    gain_log: tuple = (-0.2, 0.2)
    shift_mm: float = 0.8
    noise_rel: tuple = (0.0, 0.05)


@dataclass
class FemCfg:
    arm: str = "sup"
    n_labels: int = 230
    seed: int = 0
    split_seed: int = 42
    steps: int = 12000
    batch_l: int = 32
    batch_u: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_frac: float = 0.15
    ramp_frac: float = 0.15
    alpha: float = 1.0
    prior_kl: float = 0.1
    aug_noise: float = 0.02
    aug_shift_px: float = 0.5
    aug_gain: float = 0.05
    device: str = "auto"
    eval_every: int = 1000


POOL = {"label": 2310, "unlab": 20000, "val": 2000, "test": 3000}


# --------------------------------------------------------------------------- synthesis
def fem_library(dev) -> FemDataset:
    return load_compact(os.path.join(paths.data_dir(), "fem_lib_v1.npz"), device=dev)


def draw(n: int, gen: torch.Generator, dev, nu: Nuisance = Nuisance()) -> dict:
    def u(lo, hi, size=(n,)):
        return lo + (hi - lo) * torch.rand(size, generator=gen, device=dev)
    lo, hi = torch.tensor(BOX_LO, device=dev), torch.tensor(BOX_HI, device=dev)
    return {"shape": torch.randint(len(SHAPES), (n,), generator=gen, device=dev),
            "wld": lo + (hi - lo) * torch.rand((n, 3), generator=gen, device=dev),
            "freq": torch.tensor(FREQS, device=dev)[torch.randint(3, (n,), generator=gen, device=dev)],
            "delta_5k": u(*nu.delta_5k), "h": u(*nu.height),
            "beta_rel": torch.polar(torch.exp(u(math.log(nu.beta_rel[0]), math.log(nu.beta_rel[1]))), u(*nu.beta_phase)),
            "gain": torch.exp(u(*nu.gain_log)), "shift": u(-nu.shift_mm, nu.shift_mm, (n, 2)),
            "noise_rel": u(*nu.noise_rel)}


def forward_map(ds: FemDataset, shape: Tensor, wld: Tensor, m: dict, idx=None) -> Tensor:
    """FEM map (B, 32, 32) of (shape, wld) under the measurement models m (absolute beta)."""
    take = (lambda v: v) if idx is None else (lambda v: v[idx])
    delta = take(m["delta_5k"]) * torch.sqrt(5000.0 / take(m["freq"]))
    S, valid = ds.sensor_at(shape, wld, delta, take(m["h"]), take(m["shift"]))
    if not bool(valid.all()):
        raise ValueError("geometry outside the FEM library")
    return ds.measure(S, shape, take(m["beta_abs"]), take(m["gain"]), beta_relative=False)


@torch.no_grad()
def synthesise_pool(ds: FemDataset, n: int, gen: torch.Generator, dev, chunk: int = 1024) -> dict:
    m = draw(n, gen, dev)
    clean = torch.empty((n, 32, 32), device=dev)
    beta_abs = torch.empty(n, dtype=torch.complex64, device=dev)
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        delta = m["delta_5k"][sl] * torch.sqrt(5000.0 / m["freq"][sl])
        S, _ = ds.sensor_at(m["shape"][sl], m["wld"][sl], delta, m["h"][sl], m["shift"][sl])
        beta_abs[sl] = m["beta_rel"][sl] * S.abs().amax(dim=(-2, -1))
        clean[sl] = ds.measure(S, m["shape"][sl], beta_abs[sl], m["gain"][sl], beta_relative=False)
    sd = clean.std(dim=(-2, -1), keepdim=True)
    noisy = clean + m["noise_rel"][:, None, None] * sd * torch.randn(clean.shape, generator=gen, device=dev)
    return {**m, "beta_abs": beta_abs, "clean": clean, "noisy": noisy}


def build_pools(ds: FemDataset, split_seed: int, dev) -> dict:
    """Fixed labelled / unlabelled / val / test pools, cached on disk (independent of the training seed)."""
    path = os.path.join(paths.data_dir(), f"fem_pools_s{split_seed}.pt")
    if os.path.exists(path):
        return {k: {kk: vv.to(dev) for kk, vv in v.items()} for k, v in torch.load(path, weights_only=False).items()}
    gen = torch.Generator(device=dev).manual_seed(split_seed)
    pools = {k: synthesise_pool(ds, n, gen, dev) for k, n in POOL.items()}
    torch.save({k: {kk: vv.cpu() for kk, vv in v.items()} for k, v in pools.items()}, path)
    return pools


# --------------------------------------------------------------------------- inputs
def freq_channel(freq: Tensor) -> Tensor:
    return torch.log2(freq / 5000.0)[:, None, None, None].expand(-1, 1, 32, 32)


def raw_inputs(x: Tensor, freq: Tensor) -> Tensor:
    return torch.cat([two_channel(x, FCFG, "sim"), freq_channel(freq)], 1)


def augment(x: Tensor, cfg: FemCfg, gen: torch.Generator) -> Tensor:
    b, dev = x.shape[0], x.device
    r = lambda *s: torch.rand(*s, generator=gen, device=dev)  # noqa: E731
    x = shift_maps(x, (2 * r(b) - 1) * cfg.aug_shift_px, (2 * r(b) - 1) * cfg.aug_shift_px)
    g = 1 + (2 * r(b) - 1) * cfg.aug_gain
    sd = x.std(dim=(-2, -1), keepdim=True)
    return g[:, None, None] * x + cfg.aug_noise * r(b, 1, 1) * sd * torch.randn(x.shape, generator=gen, device=dev)


# --------------------------------------------------------------------------- losses
def supervised_loss(logits, reg, y_cls, y_norm):
    wn = MultitaskCNN.select_wld(reg, y_cls)
    return F.cross_entropy(logits, y_cls) + 3.0 * ((wn - y_norm) ** 2).mean()


def fem_physics_loss(model, xin: Tensor, target: Tensor, ds: FemDataset, m: dict, idx: Tensor,
                     prior_kl: float) -> tuple[Tensor, Tensor]:
    """Expected FEM residual over classes for unlabelled maps (target = their clean maps)."""
    logits, reg = model(xin)
    b, c = logits.shape
    wld = BOX_TS.inverse(reg.reshape(-1, 3))
    cls = torch.arange(c, device=xin.device).repeat(b)
    rep = idx.repeat_interleave(c)
    sims = forward_map(ds, cls, wld, m, rep).reshape(b, c, 32, 32)
    r = normalised_residual(target[:, None], sims, gain_mode="fixed", use_mask=False)
    p = torch.softmax(logits, 1)
    loss = (p * r).sum(1).mean()
    pm = p.mean(0)
    kl = (pm * (torch.log(pm.clamp_min(1e-12)) + math.log(c))).sum()
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite FEM physics loss")
    return loss + prior_kl * kl, r.detach()


# --------------------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(model, X: Tensor, chunk: int = 2048):
    model.eval()
    lg, wn = [], []
    for s in range(0, len(X), chunk):
        a, b = model(X[s:s + chunk])
        lg.append(a)
        wn.append(MultitaskCNN.select_wld(b, a.argmax(1)))
    return torch.cat(lg), torch.cat(wn)


def eval_pool(model, P: dict, xs: ChannelScaler) -> dict:
    X = xs.transform(raw_inputs(P["noisy"], P["freq"]))
    lg, wn = predict(model, X)
    pc = lg.argmax(1).cpu().numpy()
    pw = BOX_TS.inverse(wn.double().cpu().numpy())
    tc, tw, fr = P["shape"].cpu().numpy(), P["wld"].double().cpu().numpy(), P["freq"].cpu().numpy()
    out = {**classification(tc, pc), **regression(tw, pw)}
    for f in FREQS:
        s = fr == f
        out[f"acc_{int(f // 1000)}k"] = float((pc[s] == tc[s]).mean())
    return out


# --------------------------------------------------------------------------- training
def unl_weight(step: int, cfg: FemCfg) -> float:
    s0, s1 = cfg.warmup_frac * cfg.steps, (cfg.warmup_frac + cfg.ramp_frac) * cfg.steps
    return 0.0 if step < s0 else cfg.alpha * min(1.0, (step - s0) / max(1.0, s1 - s0))


def fit_scaler(pools: dict) -> ChannelScaler:
    U = pools["unlab"]
    return ChannelScaler().fit(raw_inputs(U["noisy"][:8000], U["freq"][:8000]))


def train_fem(cfg: FemCfg, ds: FemDataset, pools: dict, log=print):
    if cfg.arm not in ("sup", "pinn_aug"):
        raise KeyError(cfg.arm)
    dev = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=dev).manual_seed(cfg.seed)
    xs = fit_scaler(pools)
    Lp, U = pools["label"], pools["unlab"]
    nl = cfg.n_labels  # nested labelled sets: the first n of the fixed labelled pool
    y_norm = torch.tensor(BOX_TS.transform(Lp["wld"][:nl].double().cpu().numpy()), dtype=torch.float32, device=dev)
    model = MultitaskCNN(in_ch=3, per_class_regression=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    hist, t0, acc = [], time.perf_counter(), {"sup": 0.0, "unl": 0.0, "n": 0}
    for step in range(cfg.steps):
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        i = torch.randint(nl, (cfg.batch_l,), generator=gen, device=dev)
        xin = xs.transform(raw_inputs(augment(Lp["noisy"][i], cfg, gen), Lp["freq"][i]))
        logits, reg = model(xin)
        loss = supervised_loss(logits, reg, Lp["shape"][i], y_norm[i])
        acc["sup"] += loss.item()
        w = unl_weight(step, cfg)
        if w > 0 and cfg.arm == "pinn_aug":
            j = torch.randint(len(U["clean"]), (cfg.batch_u,), generator=gen, device=dev)
            xu = xs.transform(raw_inputs(augment(U["noisy"][j], cfg, gen), U["freq"][j]))
            ul, _ = fem_physics_loss(model, xu, U["clean"][j], ds, U, j, cfg.prior_kl)
            loss = loss + w * ul
            acc["unl"] += ul.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        acc["n"] += 1
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            m = eval_pool(model, pools["val"], xs)
            row = {"step": step + 1, "sup": acc["sup"] / acc["n"], "unl": acc["unl"] / acc["n"], "w": w,
                   "diag_acc": m["acc"], "diag_mae_W": m["mae_W"], "diag_mae_L": m["mae_L"], "diag_mae_D": m["mae_D"],
                   "time_s": time.perf_counter() - t0}
            hist.append(row)
            log(f"  [{cfg.arm} n{nl} s{cfg.seed}] step {step + 1:6d} sup {row['sup']:.4f} unl {row['unl']:.4f} diag acc "
                f"{m['acc']:.4f} mae W/L/D {m['mae_W']:.3f}/{m['mae_L']:.3f}/{m['mae_D']:.3f} {row['time_s']:.0f}s")
            acc = {"sup": 0.0, "unl": 0.0, "n": 0}
    res = {"cfg": asdict(cfg), "test": eval_pool(model, pools["test"], xs), "train_time_s": time.perf_counter() - t0,
           "scalers": {"x": xs.state(), "y": BOX_TS.state()}}
    return model, res, pd.DataFrame(hist)
