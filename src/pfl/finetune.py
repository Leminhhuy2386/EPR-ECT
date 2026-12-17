"""Fine-tuning a simulation-pretrained model on the real 5 kHz scans, leave-one-crack-out.

Folds: the 2 scans of one crack are held out; the 18 scans of the other 9 cracks are labelled.
Every arm uses the same steps, optimiser, augmentation and simulated replay batch (the
pretraining label budget only).

  ft_sup     supervised loss on real + simulated labelled batches          ("no PINN")
  ft_pinn    + physics loss on simulated unlabelled maps (as in pretraining)
             + physics class evidence on every real scan of the fold, including the 2
               held-out scans, which are used WITHOUT labels (transductive, label-free):
               r*_k = min over the sizes of class k (simulated library) and over integer
               shifts in +-2 px of 1 - R^2 of real ~= g0 * F + offset, with g0 the median gain
               of the 9 training cracks at their labels. q = softmax(-r* / T), T fitted by
               maximum likelihood on the 9 training cracks only. Loss: KL(q || p).
               (Revised after the first LOCO pilot, in which a local residual-descent term at
               weight 0.5 was overruled by the supervised term; see README.)
             + optional local residual descent on the predicted sizes (gamma_real, default 0:
               the forward model's amplitude is inconsistent across shapes on real scans).
  ft_ent     control for the transductive access: + entropy minimisation on the held-out
             scans (uses the same unlabelled inputs, no physics).

Real labels of the held-out crack are only read when the fold is scored.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import paths
from .data.features import ChannelScaler, real_inputs
from .data.real import load_real
from .eval.metrics import per_crack_aggregate
from .losses.physics import normalised_residual
from .models.cnn import MultitaskCNN
from .physics.measurement import gain_offset_fit, shift_maps, valid_mask
from .semisup import SimCfg, SimData, augment, physics_loss, pick_device, predict, supervised_loss, to_input

Tensor = torch.Tensor
FT_ARMS = ("ft_sup", "ft_pinn", "ft_ent", "zero_shot", "physics_only")
T_GRID = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
SHIFTS = [(a, b) for a in range(-2, 3) for b in range(-2, 3)]


@dataclass
class FtCfg:
    arm: str = "ft_sup"
    steps: int = 400
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_sim: int = 32
    batch_sim_u: int = 64
    alpha_sim: float = 1.0  # physics on simulated unlabelled maps (ft_pinn)
    beta_real: float = 1.0  # physics class evidence on real scans, KL(q || p) (ft_pinn)
    gamma_real: float = 0.0  # local residual descent on real scans (ft_pinn)
    ent_weight: float = 0.5  # entropy minimisation weight (ft_ent)
    freq: float = 5000.0
    seed: int = 0
    device: str = "auto"


def load_pretrained(path: str, dev) -> tuple[MultitaskCNN, ChannelScaler, dict]:
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = MultitaskCNN(per_class_regression=True).to(dev)
    m.load_state_dict(ck["state"])
    return m, ChannelScaler.from_state(ck["scalers"]["x"]), ck["cfg"]


def fold_gain(sur, ts, x0: Tensor, cls: Tensor, wld: np.ndarray, mask: Tensor) -> float:
    """Median over the given (training) scans of the gain at their labels, best shift."""
    dev = x0.device
    sim = sur(cls, torch.tensor(wld, dtype=torch.float32, device=dev))
    best_r = torch.full((len(x0),), float("inf"), device=dev)
    best_g = torch.zeros(len(x0), device=dev)
    for a, b in SHIFTS:
        sh = shift_maps(sim, torch.full((len(x0),), float(a), device=dev), torch.full((len(x0),), float(b), device=dev))
        g, _, r = gain_offset_fit(sh, x0, mask)
        better = r < best_r
        best_r, best_g = torch.where(better, r, best_r), torch.where(better, g, best_g)
    return float(best_g.median())


def class_evidence(maps: Tensor, D: SimData, g0: float, mask: Tensor, chunk: int = 4096) -> Tensor:
    """r*_k per scan: best fixed-gain residual over the library maps of class k and integer shifts."""
    cube = D.surrogate.cube  # (C, nW, nL, nD, 32, 32)
    c = cube.shape[0]
    lib = cube.reshape(c, -1, 32, 32)
    n = mask.sum()
    out = torch.full((len(maps), c), float("inf"), device=maps.device)
    for a, b in SHIFTS:
        m = torch.roll(maps, shifts=(a, b), dims=(-2, -1))
        mm = (m * mask).sum((-2, -1)) / n
        m0 = (m - mm[:, None, None]) * mask
        tot = (m0 ** 2).sum((-2, -1))
        for k in range(c):
            for s in range(0, lib.shape[1], chunk):
                L = lib[k, s:s + chunk]
                l0 = (L - ((L * mask).sum((-2, -1)) / n)[:, None, None]) * mask
                r = ((m0[:, None] - g0 * l0[None]) ** 2).sum((-2, -1)) / tot[:, None]
                out[:, k] = torch.minimum(out[:, k], r.min(1).values)
    return out


def fit_temperature(r: Tensor, y: Tensor) -> float:
    """Maximum-likelihood temperature of q = softmax(-r / T) on labelled (training) scans."""
    ll = [float(torch.log_softmax(-r / t, 1).gather(1, y[:, None]).mean()) for t in T_GRID]
    return T_GRID[int(np.argmax(ll))]


def real_physics_loss(model, x_in: Tensor, x0: Tensor, D: SimData, g0: float, mask: Tensor) -> tuple[Tensor, Tensor]:
    logits, reg = model(x_in)
    b, c = logits.shape
    dev = x0.device
    wld_mm = D.ts.inverse(reg.reshape(-1, 3))
    sims = D.surrogate(torch.arange(c, device=dev).repeat(b), wld_mm)  # (B*C, 32, 32)
    rmin = None
    for a, s in SHIFTS:
        sh = shift_maps(sims, torch.full((b * c,), float(a), device=dev), torch.full((b * c,), float(s), device=dev))
        r = normalised_residual(x0[:, None], sh.reshape(b, c, 32, 32), gain_mode="fixed",
                                gain=torch.tensor(g0, device=dev), use_mask=True)
        rmin = r if rmin is None else torch.minimum(rmin, r)
    p = torch.softmax(logits, 1)
    loss = (p * rmin).sum(1).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite real physics loss")
    return loss, rmin.detach()


def run_lodo(model_path: str, D: SimData, cfg: FtCfg, log=print) -> tuple[pd.DataFrame, dict]:
    if cfg.arm not in FT_ARMS:
        raise KeyError(cfg.arm)
    dev = pick_device(cfg.device)
    real = load_real(paths.real_path())
    sel = real.freq == cfg.freq
    maps = torch.tensor(real.maps[sel], dtype=torch.float32, device=dev)
    cid, scls, swld = real.crack_id[sel], real.shape_idx[sel], real.wld[sel]
    mask = valid_mask(device=dev)
    rows = []
    for c in np.unique(cid):
        torch.manual_seed(cfg.seed * 100 + int(c))
        gen = torch.Generator(device=dev).manual_seed(cfg.seed * 100 + int(c))
        model, xs, pcfg = load_pretrained(model_path, dev)
        if not np.allclose(xs.mean, D.xs.mean):
            raise ValueError("pretrained scaler differs from the simulated data scaler")
        tr = np.where(cid != c)[0]
        te = np.where(cid == c)[0]
        x_real = xs.transform(real_inputs(maps, D.fcfg))
        y_cls_r = torch.tensor(scls[tr], device=dev)
        y_norm_r = torch.tensor(D.ts.transform(swld[tr]), dtype=torch.float32, device=dev)
        g0 = fold_gain(D.surrogate, D.ts, maps[tr], y_cls_r, swld[tr], mask)
        T, q = float("nan"), None
        if cfg.arm in ("ft_pinn", "physics_only"):
            r_star = class_evidence(maps, D, g0, mask)
            T = fit_temperature(r_star[tr], y_cls_r)
            q = torch.softmax(-r_star / T, 1)
        if cfg.arm not in ("zero_shot", "physics_only"):
            opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
            scfg = SimCfg(**pcfg)
            str_ = torch.tensor(D.split.train, device=dev)
            unlab_pool = D.split.unlabeled if len(D.split.unlabeled) else D.split.train
            sun = torch.tensor(unlab_pool, device=dev)
            for step in range(cfg.steps):
                model.train()
                for gr in opt.param_groups:
                    gr["lr"] = 0.5 * cfg.lr * (1 + math.cos(math.pi * step / cfg.steps))
                xr = xs.transform(real_inputs(augment(maps[tr], scfg, gen), D.fcfg))
                j = str_[torch.randint(len(str_), (cfg.batch_sim,), generator=gen, device=dev)]
                xsim = to_input(augment(D.ch0[j], scfg, gen), D)
                logits, reg = model(torch.cat([xr, xsim]))
                loss = supervised_loss(logits, reg, torch.cat([y_cls_r, D.y_cls[j]]), torch.cat([y_norm_r, D.y_norm[j]]))
                if cfg.arm == "ft_pinn":
                    ju = sun[torch.randint(len(sun), (cfg.batch_sim_u,), generator=gen, device=dev)]
                    ps, _ = physics_loss(model, D.X[ju], D.ch0[ju], D, scfg.prior_kl)
                    lg_all, _ = model(x_real)  # all scans of the fold, no labels
                    kl = (q * (torch.log(q.clamp_min(1e-12)) - torch.log_softmax(lg_all, 1))).sum(1).mean()
                    loss = loss + cfg.alpha_sim * ps + cfg.beta_real * kl
                    if cfg.gamma_real > 0:
                        pr, _ = real_physics_loss(model, x_real, maps, D, g0, mask)
                        loss = loss + cfg.gamma_real * pr
                elif cfg.arm == "ft_ent":
                    lg_t, _ = model(x_real[te])
                    pt = torch.softmax(lg_t, 1)
                    loss = loss + cfg.ent_weight * -(pt * torch.log(pt.clamp_min(1e-12))).sum(1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
        lg, wn = predict(model, x_real[te])
        logp = torch.log_softmax(lg, 1).cpu().numpy()
        if cfg.arm == "physics_only":  # label-free template matching, sizes from the network are ignored
            logp = torch.log(q[te].clamp_min(1e-12)).cpu().numpy()
        pw = D.ts.inverse(wn.double().cpu().numpy())
        _, cc, cw = per_crack_aggregate(cid[te], logp, None, pw)
        rows.append({"crack": int(c), "true_class": int(scls[te][0]), "pred_class": int(cc[0]),
                     "true_W": float(swld[te][0, 0]), "true_D": float(swld[te][0, 2]),
                     "pred_W": float(cw[0, 0]), "pred_L": float(cw[0, 1]), "pred_D": float(cw[0, 2]), "g0": g0, "T": T})
        log(f"    fold {c:2d}: true {scls[te][0]} pred {cc[0]}  W {cw[0, 0]:.2f}/{swld[te][0, 0]:.2f}  "
            f"D {cw[0, 2]:.2f}/{swld[te][0, 2]:.2f}  g0 {g0:.2f}  T {T:g}")
    df = pd.DataFrame(rows)
    summ = {"cfg": asdict(cfg), "crack_acc": float((df.true_class == df.pred_class).mean()),
            "mae_W": float((df.pred_W - df.true_W).abs().mean()), "mae_D": float((df.pred_D - df.true_D).abs().mean()),
            "mae_L": float((df.pred_L - 10.0).abs().mean())}
    return df, summ
