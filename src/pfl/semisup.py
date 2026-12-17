"""Label-efficient training on simulated maps.

Arms (identical network, optimiser, schedule, step count and labelled set):
  sup          supervised loss on the labelled subset only (the "no PINN" baseline)
  pseudo       + non-physics semi-supervised loss on unlabelled maps (FixMatch-style
               pseudo-labels from a weak view, trained on a strong view). Control: tells
               whether a gain comes from the physics or just from using unlabelled maps.
  pinn_legacy  + legacy physics term: residual at the TRUE class on the LABELLED batch
               (what the old code did; it carries no information beyond the labels)
  pinn         + physics-consistency loss on UNLABELLED maps: the predicted class
               probabilities and per-class sizes are pushed through the forward model and
               must reproduce the input map. No label enters this term.
  pinn_aug     as pinn, but the network sees an augmented copy (noise / shift / gain) of the
               unlabelled map while the residual is taken against the clean simulated map.

Fixes relative to the legacy scripts (cnn/main_percent_*.py):
  * one optimiser step per batch for every arm, same number of steps (legacy NoPINN did
    one step per epoch);
  * no checkpoint selection on labelled validation data (the last iterate is used, cosine
    schedule), so the label budget is the only labelled data a run sees;
  * fixed loss weights instead of EMA-normalised Kendall weights (which drifted);
  * the physics term uses predicted classes, a sigmoid range equal to the forward-model
    grid (no clamp that zeroes gradients), and raises instead of silently returning 0;
  * fp32 only (no AMP on Pascal).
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
from .data.features import ChannelScaler, FeatureConfig, TargetScaler, gaussian_blur, real_inputs, two_channel
from .data.real import load_real
from .data.sim import load_sim
from .data.splits import legacy_percent_split
from .eval.metrics import classification, per_crack_aggregate, regression
from .losses.physics import normalised_residual
from .models.cnn import MultitaskCNN
from .physics.constants import D_RANGE, L_RANGE, SHAPES, W_RANGE
from .physics.forward import probe_transform
from .physics.library import LibrarySurrogate
from .physics.measurement import shift_maps

Tensor = torch.Tensor
ARMS = (
    "sup",
    "pseudo",
    "pinn_legacy",
    "pinn",
    "pinn_aug",
    "pinn_detached",
    "pinn_hard",
    "pinn_aug_hard",
    "pinn_lab_epr",
    "pinn_lab_eq7",
)


@dataclass
class SimCfg:
    arm: str = "sup"
    percent: float = 1.0  # labelled share of the training pool, per class (legacy class_subset)
    seed: int = 0
    split_seed: int = 42
    steps: int = 12000
    batch_l: int = 32
    batch_u: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_frac: float = 0.15  # supervised-only share of the steps before the unlabelled term
    ramp_frac: float = 0.15  # linear ramp of the unlabelled-term weight after the warm-up
    alpha: float = 1.0  # weight of the physics / pseudo-label term
    prior_kl: float = 0.1  # keeps the mean predicted class distribution from collapsing
    pseudo_tau: float = 0.95
    aug: bool = True  # noise / shift / small gain augmentation of the labelled batches (all arms)
    surrogate: str = "exact"  # "exact": library of the data grid; "offset": half-step offset grid (no inverse crime)
    phys_aug: bool = False  # physics input = augmented map, residual against the clean simulated map
    noise_rel: float = 0.02
    shift_px: float = 1.0
    gain_jitter: float = 0.05
    device: str = "auto"
    eval_every: int = 1000


# --------------------------------------------------------------------------- data
@dataclass
class SimData:
    ch0: Tensor  # (N, 32, 32) differential maps (physics space)
    X: Tensor  # (N, 2, 32, 32) scaled inputs
    y_cls: Tensor
    y_norm: Tensor
    wld: np.ndarray
    shape_idx: np.ndarray
    split: object
    xs: ChannelScaler
    ts: TargetScaler
    fcfg: FeatureConfig
    surrogate: LibrarySurrogate


GRID_TS = TargetScaler(np.array([W_RANGE[0], L_RANGE[0], D_RANGE[0]]), np.array([W_RANGE[1], L_RANGE[1], D_RANGE[1]]))


def load_sim_data(cfg: SimCfg, dev: torch.device, sim=None) -> SimData:
    sim = sim or load_sim(paths.sim_path(5, 1))
    split = legacy_percent_split(sim.shape_idx, cfg.percent, cfg.split_seed)
    fcfg = FeatureConfig("parity", border_null=True, smooth_sigma=0.0)
    si = torch.tensor(sim.shape_idx, device=dev)
    raw = torch.tensor(sim.raw_hz, dtype=torch.float32, device=dev)
    ch0 = probe_transform(raw, si)
    del raw
    X = two_channel(ch0, fcfg, "sim")
    # Input scaler from the unlabelled + labelled training maps (needs no labels).
    pool = np.concatenate([split.train, split.unlabeled])
    xs = ChannelScaler().fit(X[torch.tensor(pool, device=dev)])
    X = xs.transform(X)
    ts = GRID_TS  # sigmoid output in (0, 1) spans exactly the forward-model grid
    y_norm = torch.tensor(ts.transform(sim.wld), dtype=torch.float32, device=dev)
    if cfg.surrogate == "exact":
        sur = LibrarySurrogate(sim.raw_hz, sim.shape_idx, sim.wld, dev)
    elif cfg.surrogate == "offset":
        z = np.load(os.path.join(paths.data_dir(), "sim_5k_offset.npz"))
        sur = LibrarySurrogate(z["raw_hz"], z["shape_idx"], z["wld"], dev)
    else:
        raise KeyError(cfg.surrogate)
    return SimData(ch0=ch0, X=X, y_cls=si, y_norm=y_norm, wld=sim.wld, shape_idx=sim.shape_idx, split=split,
                   xs=xs, ts=ts, fcfg=fcfg, surrogate=sur)


def augment(ch0: Tensor, cfg: SimCfg, gen: torch.Generator, strength: float = 1.0) -> Tensor:
    """Measurement-like perturbations of differential maps: shift, gain, white noise."""
    b, dev = ch0.shape[0], ch0.device
    r = lambda *s: torch.rand(*s, generator=gen, device=dev)  # noqa: E731
    x = shift_maps(ch0, (2 * r(b) - 1) * cfg.shift_px * strength, (2 * r(b) - 1) * cfg.shift_px * strength)
    g = 1 + (2 * r(b) - 1) * cfg.gain_jitter * strength
    std = x.std(dim=(-2, -1), keepdim=True)
    noise = torch.randn(x.shape, generator=gen, device=dev)
    return g[:, None, None] * x + cfg.noise_rel * strength * r(b, 1, 1) * std * noise


def to_input(ch0: Tensor, D: SimData) -> Tensor:
    return D.xs.transform(two_channel(ch0, D.fcfg, "sim"))


# --------------------------------------------------------------------------- losses
def supervised_loss(logits: Tensor, reg: Tensor, y_cls: Tensor, y_norm: Tensor) -> Tensor:
    wn = MultitaskCNN.select_wld(reg, y_cls)
    return F.cross_entropy(logits, y_cls) + 3.0 * ((wn - y_norm) ** 2).mean()


def physics_loss(model: MultitaskCNN, x_in: Tensor, x0: Tensor, D: SimData, prior_kl: float, detach_weights: bool = False) -> tuple[Tensor, dict]:
    """Expected residual over classes, label-free.

    x0: (B, 32, 32) differential maps the network sees (physics space). For every class k the
    forward model is evaluated at the k-th predicted size; r_k = 1 - R^2 of x0 against it
    (offset fitted, gain fixed to the simulator's). loss = E_p[r] + prior_kl * KL(mean p || U).
    """
    logits, reg = model(x_in)
    b, c = logits.shape
    dev = x0.device
    wld_mm = D.ts.inverse(reg.reshape(-1, 3))
    cls = torch.arange(c, device=dev).repeat(b)
    sims = D.surrogate(cls, wld_mm).reshape(b, c, 32, 32)
    r = normalised_residual(x0[:, None], sims, gain_mode="fixed", use_mask=False)  # (B, C)
    p = torch.softmax(logits, 1)
    loss = ((p.detach() if detach_weights else p) * r).sum(1).mean()
    pm = p.mean(0)
    kl = (pm * (torch.log(pm.clamp_min(1e-12)) + math.log(c))).sum()
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite physics loss")
    return loss + prior_kl * kl, {"resid": loss.detach(), "argmin_agree": (r.argmin(1) == logits.argmax(1)).float().mean().detach()}


def hard_physics_loss(model: MultitaskCNN, x_in: Tensor, x0: Tensor, D: SimData, prior_kl: float) -> tuple[Tensor, dict]:
    """Hard single-shape physics residual (Eq. 7) at argmax class on unlabelled maps.

    Unlike EPR, argmax severs the direct gradient path from the physics residual to class logits;
    geometry gradients still flow through the selected shape's regression head and shared backbone.
    """
    logits, reg = model(x_in)
    c = logits.shape[1]
    k_hat = logits.argmax(1)
    wld_mm = D.ts.inverse(MultitaskCNN.select_wld(reg, k_hat))
    sim = D.surrogate(k_hat, wld_mm)
    r_hard = normalised_residual(x0, sim, gain_mode="fixed", use_mask=False)
    loss_r = r_hard.mean()
    if not torch.isfinite(loss_r):
        raise FloatingPointError("non-finite hard physics loss")
    if prior_kl > 0:
        p = torch.softmax(logits, 1)
        pm = p.mean(0)
        kl = (pm * (torch.log(pm.clamp_min(1e-12)) + math.log(c))).sum()
        total = loss_r + prior_kl * kl
    else:
        kl = torch.zeros((), device=x0.device, dtype=loss_r.dtype)
        total = loss_r
    return total, {"resid": loss_r.detach(), "kl": kl.detach()}


def legacy_physics_loss(model_out_reg: Tensor, y_cls: Tensor, x0: Tensor, D: SimData) -> Tensor:
    """Legacy term: log1p(SSE / ||x||^2) at the TRUE class, on labelled inputs."""
    wld_mm = D.ts.inverse(MultitaskCNN.select_wld(model_out_reg, y_cls))
    sim = D.surrogate(y_cls, wld_mm)
    sse = ((x0 - sim) ** 2).sum((-2, -1))
    return torch.log1p(sse / (x0 ** 2).sum((-2, -1)).clamp_min(1e-30)).mean()


def labeled_eq7_physics_loss(model_out_reg: Tensor, y_cls: Tensor, x0: Tensor, D: SimData) -> Tensor:
    """Centered normalised residual (Eq. 7) at the TRUE class, on labelled inputs."""
    wld_mm = D.ts.inverse(MultitaskCNN.select_wld(model_out_reg, y_cls))
    sim = D.surrogate(y_cls, wld_mm)
    loss = normalised_residual(x0, sim, gain_mode="fixed", use_mask=False).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite labeled Eq.7 physics loss")
    return loss


def pseudo_label_loss(model: MultitaskCNN, x0_u: Tensor, D: SimData, cfg: SimCfg, gen: torch.Generator) -> tuple[Tensor, dict]:
    """FixMatch-style: weak view -> confident pseudo-labels (class + its sizes), strong view learns them."""
    with torch.no_grad():
        lw, rw = model(to_input(augment(x0_u, cfg, gen, 0.5), D))
        pw = torch.softmax(lw, 1)
        conf, pc = pw.max(1)
        mask = (conf >= cfg.pseudo_tau).float()
        tw = MultitaskCNN.select_wld(rw, pc)
    ls, rs = model(to_input(augment(x0_u, cfg, gen, 2.0), D))
    ce = (F.cross_entropy(ls, pc, reduction="none") * mask).mean()
    mse = ((((MultitaskCNN.select_wld(rs, pc) - tw) ** 2).mean(1)) * mask).mean() * 3.0
    return ce + mse, {"mask": mask.mean().detach()}


# --------------------------------------------------------------------------- evaluation
@torch.no_grad()
def predict_all_classes(model: MultitaskCNN, X: Tensor, chunk: int = 4096) -> tuple[Tensor, Tensor]:
    """Return raw logits (N, C) and per-class normalized regression outputs (N, C, 3)."""
    model.eval()
    out_l, out_r = [], []
    for s in range(0, len(X), chunk):
        lg, rg = model(X[s:s + chunk])
        out_l.append(lg)
        out_r.append(rg)
    return torch.cat(out_l), torch.cat(out_r)


@torch.no_grad()
def predict(model: MultitaskCNN, X: Tensor, chunk: int = 4096) -> tuple[Tensor, Tensor]:
    lg, rg = predict_all_classes(model, X, chunk=chunk)
    return lg, MultitaskCNN.select_wld(rg, lg.argmax(1))


def eval_sim(model, D: SimData, idx: np.ndarray, noisy: bool = False, seed: int = 123) -> dict:
    it = torch.tensor(idx, device=D.X.device)
    if noisy:  # fixed perturbation of the test maps: 3 % noise, +-1 px shift, +-5 % gain
        gen = torch.Generator(device=D.X.device).manual_seed(seed)
        c = SimCfg(noise_rel=0.03, shift_px=1.0, gain_jitter=0.05)
        x = torch.cat([to_input(augment(D.ch0[it[s:s + 4096]], c, gen), D) for s in range(0, len(it), 4096)])
    else:
        x = D.X[it]
    lg, wn = predict(model, x)
    pc = lg.argmax(1).cpu().numpy()
    pw = D.ts.inverse(wn.double().cpu().numpy())
    return {**classification(D.shape_idx[idx], pc), **regression(D.wld[idx], pw)}


def eval_real_zero_shot(model, D: SimData) -> dict:
    real = load_real(paths.real_path())
    dev = D.X.device
    x = D.xs.transform(real_inputs(torch.tensor(real.maps, dtype=torch.float32, device=dev), D.fcfg))
    lg, wn = predict(model, x)
    logp = torch.log_softmax(lg, 1).cpu().numpy()
    pw = D.ts.inverse(wn.double().cpu().numpy())
    sel = real.freq == 5000.0
    cracks, cc, cw = per_crack_aggregate(real.crack_id[sel], logp[sel], None, pw[sel])
    tc = np.array([real.shape_idx[real.crack_id == c][0] for c in cracks])
    tw = np.array([real.wld[real.crack_id == c][0] for c in cracks])
    reg = regression(tw, cw)
    return {"crack_acc_5k": float((cc == tc).mean()), "mae_W_5k": reg["mae_W"], "mae_D_5k": reg["mae_D"]}


# --------------------------------------------------------------------------- training
def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def lr_at(step: int, cfg: SimCfg) -> float:
    w = 200
    if step < w:
        return cfg.lr * (step + 1) / w
    return 0.5 * cfg.lr * (1 + math.cos(math.pi * (step - w) / max(1, cfg.steps - w)))


def unl_weight(step: int, cfg: SimCfg) -> float:
    s0, s1 = cfg.warmup_frac * cfg.steps, (cfg.warmup_frac + cfg.ramp_frac) * cfg.steps
    if step < s0:
        return 0.0
    return cfg.alpha * min(1.0, (step - s0) / max(1.0, s1 - s0))


def train_sim(cfg: SimCfg, D: SimData | None = None, log=print) -> tuple[MultitaskCNN, dict, pd.DataFrame]:
    if cfg.arm not in ARMS:
        raise KeyError(cfg.arm)
    dev = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    gen = torch.Generator(device=dev).manual_seed(cfg.seed)
    D = D or load_sim_data(cfg, dev)
    model = MultitaskCNN(per_class_regression=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    tr = torch.tensor(D.split.train, device=dev)
    un = torch.tensor(D.split.unlabeled, device=dev)
    va = D.split.val[:2000]  # diagnostics only, never used for selection
    hist, t0 = [], time.perf_counter()
    acc = {"sup": 0.0, "unl": 0.0, "n": 0}
    for step in range(cfg.steps):
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        idx = tr[torch.randint(len(tr), (cfg.batch_l,), generator=gen, device=dev)]
        x0 = D.ch0[idx]
        xin = to_input(augment(x0, cfg, gen), D) if cfg.aug else D.X[idx]
        logits, reg = model(xin)
        loss = supervised_loss(logits, reg, D.y_cls[idx], D.y_norm[idx])
        acc["sup"] += loss.item()
        w = unl_weight(step, cfg)
        if w > 0 and cfg.arm != "sup":
            if cfg.arm == "pinn_legacy":
                ul = legacy_physics_loss(reg, D.y_cls[idx], x0, D)
            elif cfg.arm == "pinn_lab_eq7":
                ul = labeled_eq7_physics_loss(reg, D.y_cls[idx], x0, D)
            elif cfg.arm == "pinn_lab_epr":
                j = tr[torch.randint(len(tr), (cfg.batch_u,), generator=gen, device=dev)]
                ul, _ = physics_loss(model, D.X[j], D.ch0[j], D, cfg.prior_kl)
            else:
                j = un[torch.randint(len(un), (cfg.batch_u,), generator=gen, device=dev)]
                if cfg.arm in ("pinn", "pinn_aug", "pinn_detached"):
                    aug_u = cfg.phys_aug or cfg.arm == "pinn_aug"
                    xu = to_input(augment(D.ch0[j], cfg, gen), D) if aug_u else D.X[j]
                    ul, _ = physics_loss(model, xu, D.ch0[j], D, cfg.prior_kl, detach_weights=cfg.arm == "pinn_detached")
                elif cfg.arm in ("pinn_hard", "pinn_aug_hard"):
                    aug_u = cfg.phys_aug or cfg.arm == "pinn_aug_hard"
                    xu = to_input(augment(D.ch0[j], cfg, gen), D) if aug_u else D.X[j]
                    ul, _ = hard_physics_loss(model, xu, D.ch0[j], D, cfg.prior_kl)
                else:
                    ul, _ = pseudo_label_loss(model, D.ch0[j], D, cfg, gen)
            loss = loss + w * ul
            acc["unl"] += ul.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        acc["n"] += 1
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            m = eval_sim(model, D, va)
            row = {"step": step + 1, "sup": acc["sup"] / acc["n"], "unl": acc["unl"] / acc["n"], "w": w,
                   "diag_acc": m["acc"], "diag_mae_W": m["mae_W"], "diag_mae_L": m["mae_L"], "diag_mae_D": m["mae_D"],
                   "time_s": time.perf_counter() - t0}
            hist.append(row)
            log(f"  [{cfg.arm} {cfg.percent:g}% s{cfg.seed}] step {step + 1:6d} sup {row['sup']:.4f} unl {row['unl']:.4f} "
                f"diag acc {m['acc']:.4f} mae W/L/D {m['mae_W']:.3f}/{m['mae_L']:.3f}/{m['mae_D']:.3f} {row['time_s']:.0f}s")
            acc = {"sup": 0.0, "unl": 0.0, "n": 0}
    res = {"cfg": asdict(cfg), "n_labels": int(len(D.split.train)), "n_unlabeled": int(len(D.split.unlabeled)),
           "test_clean": eval_sim(model, D, D.split.test), "test_noisy": eval_sim(model, D, D.split.test, noisy=True),
           "real_zero_shot": eval_real_zero_shot(model, D), "train_time_s": time.perf_counter() - t0,
           "scalers": {"x": D.xs.state(), "y": D.ts.state()}}
    return model, res, pd.DataFrame(hist)
