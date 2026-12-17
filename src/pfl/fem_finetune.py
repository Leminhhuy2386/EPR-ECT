"""Leave-one-crack-out fine-tuning on all 40 real scans with the calibrated FEM model
(reports/04_du_lieu/prereg_sim2real.md).

Fold k holds out every scan of crack k (2 at 5 kHz, 1 at 10, 1 at 20). All real-data physics of
the fold uses row k of data/fem_folds_v2.csv (delta_5k, height, complex beta and gain per
frequency), which ectinv fitted on the 9 other cracks. Real maps are divided by the fold gain of
their frequency (FEM units, the units of the simulated pretraining maps).

  zero_shot     pretrained network, no adaptation
  ft_sup        supervised on the 36 real training scans + simulated labelled replay
  ft_pinn       + simulated physics (as in pretraining)
                + physics class evidence on every scan of the fold, held-out scans included,
                  without labels: q = softmax(-r*/T), r*_k the best FEM residual over a geometry
                  grid of class k and over sensor shifts; T fitted on the training cracks; KL(q || p)
                + gamma * local residual descent of the predicted sizes against the FEM model
  ft_pinn_kl    ft_pinn with gamma = 0
  physics_only  FEM template matching, no learning (class from r*, sizes of the best template)

Residuals are 1 - R^2 inside the crack ROI (rows 10-21, columns 4-27) with a fitted offset and
the fold gain, as in the ectinv calibration.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import paths
from .data.features import ChannelScaler
from .data.real import load_real
from .fem_train import BOX_TS, FREQS, FemCfg, augment, fem_physics_loss, predict, raw_inputs, supervised_loss
from .models.cnn import MultitaskCNN
from .physics.constants import SHAPES
from .physics.fem_dataset import FemDataset
from .physics.measurement import shift_maps
from .semisup import pick_device

Tensor = torch.Tensor
FT_ARMS = ("zero_shot", "ft_sup", "ft_pinn", "ft_pinn_kl", "physics_only")
ROI = (slice(10, 22), slice(4, 28))
T_GRID = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
SHIFT_PX = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
GRID = (np.round(np.arange(0.3, 1.5001, 0.1), 3), np.arange(5.0, 20.001, 1.0), np.arange(0.25, 3.5001, 0.25))


@dataclass
class FemFtCfg:
    arm: str = "ft_sup"
    steps: int = 400
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_sim: int = 32
    batch_sim_u: int = 64
    alpha_sim: float = 1.0
    beta_real: float = 1.0
    gamma_real: float = 0.5
    seed: int = 0
    device: str = "auto"


# --------------------------------------------------------------------------- calibration and templates
def fold_calibration(k: int) -> dict:
    f = pd.read_csv(paths.data_dir() + "/fem_folds_v2.csv")
    r = f[f.crack == k].iloc[0]
    return {"delta_5k": float(r.delta_5k), "h": float(r.lift_off),
            "beta": {fr: complex(r[f"beta_{int(fr // 1000)}k_abs"] * np.exp(1j * r[f"beta_{int(fr // 1000)}k_arg"]))
                     for fr in FREQS},
            "gain": {fr: float(r[f"gain_{int(fr // 1000)}k"]) for fr in FREQS}}


def model_maps(ds: FemDataset, shape: Tensor, wld: Tensor, freq: Tensor, cal: dict) -> Tensor:
    """Unit-gain FEM maps at the fold calibration, zero sensor shift. Differentiable in wld."""
    dev = wld.device
    delta = cal["delta_5k"] * torch.sqrt(5000.0 / freq)
    h = torch.full_like(delta, cal["h"])
    beta = torch.tensor([cal["beta"][float(f)] for f in freq.tolist()], dtype=torch.complex64, device=dev)
    S, valid = ds.sensor_at(shape, wld, delta, h, torch.zeros((len(wld), 2), device=dev))
    if not bool(valid.all()):
        raise ValueError("geometry outside the FEM library")
    return ds.measure(S, shape, beta, torch.ones(len(wld), device=dev), beta_relative=False)


def roi_centred(x: Tensor) -> Tensor:
    r = x[..., ROI[0], ROI[1]]
    return r - r.mean(dim=(-2, -1), keepdim=True)


def shifted_targets(x: Tensor) -> Tensor:
    """(N, 32, 32) real maps -> (N, n_shift, 32, 32) sub-pixel shifted copies."""
    n, dev = len(x), x.device
    out = []
    for a in SHIFT_PX:
        for b in SHIFT_PX:
            out.append(shift_maps(x, torch.full((n,), a, device=dev), torch.full((n,), b, device=dev)))
    return torch.stack(out, 1)


@torch.no_grad()
def template_search(ds: FemDataset, x_fem: Tensor, freq: np.ndarray, cal: dict, dev, chunk: int = 2048) -> dict:
    """Best residual per (scan, class) over the geometry grid and the shifts, with its geometry and shift."""
    g = np.stack(np.meshgrid(*GRID, indexing="ij"), -1).reshape(-1, 3)
    n, c = len(x_fem), len(SHAPES)
    best_r = torch.full((n, c), float("inf"), device=dev)
    best_g = torch.zeros((n, c, 3), device=dev)
    best_s = torch.zeros((n, c), dtype=torch.long, device=dev)
    Y = roi_centred(shifted_targets(x_fem)).reshape(n, len(SHIFT_PX) ** 2, -1)  # (n, S, m)
    yy = (Y * Y).sum(-1)
    gt = torch.tensor(g, dtype=torch.float32, device=dev)
    for f in FREQS:
        si = np.where(freq == f)[0]
        if not len(si):
            continue
        Ys, yys = Y[si], yy[si]
        for k in range(c):
            for s in range(0, len(gt), chunk):
                w = gt[s:s + chunk]
                M = roi_centred(model_maps(ds, torch.full((len(w),), k, device=dev), w,
                                           torch.full((len(w),), f, device=dev), cal)).reshape(len(w), -1)
                # ||Y - M||^2 / ||Y||^2 for every (scan, shift, geometry)
                r = (yys[:, :, None] - 2 * torch.einsum("nsm,gm->nsg", Ys, M) + (M * M).sum(-1)[None, None]) / yys[:, :, None]
                rmin_s, sarg = r.min(1)  # over shifts: (ns, G)
                rmin, garg = rmin_s.min(1)  # over geometries
                upd = rmin < best_r[si, k]
                idx = torch.as_tensor(si, device=dev)[upd]
                best_r[idx, k] = rmin[upd]
                best_g[idx, k] = w[garg[upd]]
                best_s[idx, k] = sarg[upd, garg[upd]]
    return {"r": best_r, "wld": best_g, "shift": best_s}


def cached_template_search(ds: FemDataset, x_fem: Tensor, freq: np.ndarray, cal: dict, dev, fold: int) -> dict:
    """template_search of one fold, cached in data/fem_templates_v1/ (it does not depend on the network),
    so every configuration and machine uses the same physics evidence."""
    path = os.path.join(paths.data_dir(), "fem_templates_v1", f"fold{fold:02d}.pt")
    if os.path.exists(path):
        return {k: v.to(dev) for k, v in torch.load(path, map_location="cpu").items()}
    ts = template_search(ds, x_fem, freq, cal, dev)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({k: v.cpu() for k, v in ts.items()}, path)
    return ts


def fit_temperature(r: Tensor, y: Tensor) -> float:
    ll = [float(torch.log_softmax(-r / t, 1).gather(1, y[:, None]).mean()) for t in T_GRID]
    return T_GRID[int(np.argmax(ll))]


def real_residual_loss(model, x_in: Tensor, x_fem: Tensor, freq: Tensor, shift_idx: Tensor, ds: FemDataset,
                       cal: dict) -> Tensor:
    """E_p[ROI 1 - R^2] of the real scans against the FEM model at the predicted per-class sizes."""
    logits, reg = model(x_in)
    b, c = logits.shape
    dev = x_fem.device
    wld = BOX_TS.inverse(reg.reshape(-1, 3))
    cls = torch.arange(c, device=dev).repeat(b)
    M = roi_centred(model_maps(ds, cls, wld, freq.repeat_interleave(c), cal)).reshape(b, c, -1)
    Ysh = shifted_targets(x_fem)  # (b, S, 32, 32)
    Y = roi_centred(Ysh.gather(1, shift_idx[:, :, None, None].expand(-1, -1, 32, 32))).reshape(b, c, -1)
    r = ((Y - M) ** 2).sum(-1) / (Y * Y).sum(-1)
    loss = (torch.softmax(logits, 1) * r).sum(1).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite real FEM residual")
    return loss


# --------------------------------------------------------------------------- LOCO
def load_pretrained(path: str, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = MultitaskCNN(in_ch=3, per_class_regression=True).to(dev)
    m.load_state_dict(ck["state"])
    return m, ChannelScaler.from_state(ck["scalers"]["x"]), ck["cfg"]


def aggregate(logp: np.ndarray, wld: np.ndarray, sel: np.ndarray) -> tuple[int, np.ndarray]:
    return int(np.argmax(logp[sel].sum(0))), np.median(wld[sel], axis=0)


def run_lodo(model_path: str | None, ds: FemDataset, pools: dict, cfg: FemFtCfg, log=print) -> tuple[pd.DataFrame, dict]:
    if cfg.arm not in FT_ARMS:
        raise KeyError(cfg.arm)
    dev = pick_device(cfg.device)
    real = load_real(paths.real_path())
    maps = torch.tensor(real.maps, dtype=torch.float32, device=dev)
    freq_np = real.freq.astype(np.float64)
    freq = torch.tensor(freq_np, dtype=torch.float32, device=dev)
    cid, scls, swld = real.crack_id, real.shape_idx, real.wld
    rows = []
    for c in np.unique(cid):
        torch.manual_seed(cfg.seed * 100 + int(c))
        gen = torch.Generator(device=dev).manual_seed(cfg.seed * 100 + int(c))
        cal = fold_calibration(int(c))
        gain = torch.tensor([cal["gain"][f] for f in freq_np], dtype=torch.float32, device=dev)
        x_fem = maps / gain[:, None, None]
        tr, te = np.where(cid != c)[0], np.where(cid == c)[0]
        T, q, ts = float("nan"), None, None
        if cfg.arm in ("ft_pinn", "ft_pinn_kl", "physics_only"):
            ts = cached_template_search(ds, x_fem, freq_np, cal, dev, int(c))
            T = fit_temperature(ts["r"][tr], torch.tensor(scls[tr], device=dev))
            q = torch.softmax(-ts["r"] / T, 1)
            if dev.type == "cuda":
                torch.cuda.empty_cache()  # the template search leaves large cached blocks on a shared GPU
        if cfg.arm == "physics_only":
            logp = torch.log(q.clamp_min(1e-12)).cpu().numpy()
            best = ts["r"].argmin(1)
            pw = ts["wld"][torch.arange(len(best)), best].double().cpu().numpy()
        else:
            model, xs, pcfg = load_pretrained(model_path, dev)
            x_real = xs.transform(raw_inputs(x_fem, freq))
            if cfg.arm != "zero_shot":
                scfg = FemCfg(**pcfg)
                nl = scfg.n_labels
                Lp, U = pools["label"], pools["unlab"]
                y_norm_sim = torch.tensor(BOX_TS.transform(Lp["wld"][:nl].double().cpu().numpy()), dtype=torch.float32, device=dev)
                y_cls_r = torch.tensor(scls[tr], device=dev)
                y_norm_r = torch.tensor(BOX_TS.transform(swld[tr]), dtype=torch.float32, device=dev)
                tr_t = torch.tensor(tr, device=dev)
                opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
                for step in range(cfg.steps):
                    model.train()
                    for gr in opt.param_groups:
                        gr["lr"] = 0.5 * cfg.lr * (1 + math.cos(math.pi * step / cfg.steps))
                    xr = xs.transform(raw_inputs(augment(x_fem[tr_t], scfg, gen), freq[tr_t]))
                    i = torch.randint(nl, (cfg.batch_sim,), generator=gen, device=dev)
                    xsim = xs.transform(raw_inputs(augment(Lp["noisy"][i], scfg, gen), Lp["freq"][i]))
                    logits, reg = model(torch.cat([xr, xsim]))
                    loss = supervised_loss(logits, reg, torch.cat([y_cls_r, Lp["shape"][i]]),
                                           torch.cat([y_norm_r, y_norm_sim[i]]))
                    if cfg.arm in ("ft_pinn", "ft_pinn_kl"):
                        j = torch.randint(len(U["clean"]), (cfg.batch_sim_u,), generator=gen, device=dev)
                        xu = xs.transform(raw_inputs(augment(U["noisy"][j], scfg, gen), U["freq"][j]))
                        ps, _ = fem_physics_loss(model, xu, U["clean"][j], ds, U, j, scfg.prior_kl)
                        lg_all, _ = model(x_real)  # every scan of the fold, no labels
                        kl = (q * (torch.log(q.clamp_min(1e-12)) - torch.log_softmax(lg_all, 1))).sum(1).mean()
                        loss = loss + cfg.alpha_sim * ps + cfg.beta_real * kl
                        if cfg.arm == "ft_pinn" and cfg.gamma_real > 0:
                            loss = loss + cfg.gamma_real * real_residual_loss(model, x_real, x_fem, freq, ts["shift"], ds, cal)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
            lg, wn = predict(model, x_real)
            logp = torch.log_softmax(lg, 1).cpu().numpy()
            pw = BOX_TS.inverse(wn.double().cpu().numpy())
        row = {"crack": int(c), "true_class": int(scls[te][0]), "true_W": float(swld[te][0, 0]),
               "true_L": float(swld[te][0, 1]), "true_D": float(swld[te][0, 2]), "T": T}
        for tag, sel in (("all", te), ("5k", te[freq_np[te] == 5000.0])):
            k, w = aggregate(logp, pw, sel)
            row.update({f"pred_class_{tag}": k, f"pred_W_{tag}": float(w[0]), f"pred_L_{tag}": float(w[1]),
                        f"pred_D_{tag}": float(w[2])})
        rows.append(row)
        log(f"    fold {c:2d}: true {SHAPES[row['true_class']]:11s} pred {SHAPES[row['pred_class_all']]:11s} "
            f"(5k {SHAPES[row['pred_class_5k']]:11s}) W {row['pred_W_all']:.2f}/{row['true_W']:.2f} "
            f"D {row['pred_D_all']:.2f}/{row['true_D']:.2f}  T {T:g}")
    df = pd.DataFrame(rows)
    summ = {"cfg": asdict(cfg), "pretrained": model_path}
    for tag in ("all", "5k"):
        summ[f"crack_acc_{tag}"] = float((df.true_class == df[f"pred_class_{tag}"]).mean())
        for t in "WLD":
            summ[f"mae_{t}_{tag}"] = float((df[f"pred_{t}_{tag}"] - df[f"true_{t}"]).abs().mean())
    return df, summ
