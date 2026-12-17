"""Figures for the method/results report: reports/03_bao_cao/figures/<name>_{light,dark}.png.

uv run python scripts/make_figures.py
Everything is computed from the saved runs and data; nothing is retrained.
"""

from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.data.real import load_real  # noqa: E402
from pfl.data.sim import load_sim  # noqa: E402
from pfl.fem_finetune import ROI, SHIFT_PX, fold_calibration, model_maps  # noqa: E402
from pfl.models.cnn import MultitaskCNN  # noqa: E402
from pfl.physics.constants import SHAPES  # noqa: E402
from pfl.physics.fem_lib import load_compact  # noqa: E402
from pfl.physics.library import LibrarySurrogate  # noqa: E402
from pfl.physics.measurement import shift_maps  # noqa: E402
from pfl.semisup import SimCfg, load_sim_data  # noqa: E402
from pfl.losses.physics import normalised_residual  # noqa: E402

OUT = os.path.join(paths.REPO_ROOT, "reports", "03_bao_cao", "figures")
R = paths.runs_dir()
ECTINV_DATA = os.path.join(paths.REPO_ROOT, "..", "ectinv", "data")
SHORT = {"Ellipse": "Ellipse", "Rectangular": "Rect", "Step_R": "Step R", "Step_T": "Step T", "Triangular": "Tri"}

THEMES = {
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
              "axis": "#c3c2b7", "mid": "#f0efec",
              "s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a", "s4": "#eda100", "s5": "#e87ba4", "red": "#e34948",
              "seq": ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a",
             "axis": "#383835", "mid": "#383835",
             "s1": "#3987e5", "s2": "#d95926", "s3": "#199e70", "s4": "#c98500", "s5": "#d55181", "red": "#e66767",
             "seq": ["#262624", "#104281", "#1c5cab", "#2a78d6", "#5598e7", "#9ec5f4"]},
}
ARM = {"sup": ("s1", "no physics (sup)", "o"), "pseudo": ("s3", "pseudo-label SSL", "s"),
       "pinn_legacy": ("s4", "legacy PINN (labelled, true class)", "v"),
       "pinn": ("s5", "PINN, clean input", "D"), "pinn_aug": ("s2", "PINN, augmented input", "^")}


def style(t: dict) -> None:
    plt.rcParams.update({
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "savefig.facecolor": t["surface"],
        "text.color": t["ink"], "axes.labelcolor": t["ink2"], "axes.edgecolor": t["axis"],
        "xtick.color": t["muted"], "ytick.color": t["muted"], "xtick.labelcolor": t["ink2"], "ytick.labelcolor": t["ink2"],
        "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlecolor": t["ink"],
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2.0, "lines.markersize": 6,
    })


def div_cmap(t: dict) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("div", [t["s1"], t["mid"], t["red"]])


def save(fig, name: str, theme: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}_{theme}.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- shared data
def roi_c(x: torch.Tensor) -> torch.Tensor:
    r = x[..., ROI[0], ROI[1]]
    return r - r.mean(dim=(-2, -1), keepdim=True)


def best_fit(model: torch.Tensor, real: torch.Tensor) -> tuple[float, float, torch.Tensor]:
    """ROI 1 - R^2 of real ~ g * model + b over sub-pixel shifts of the real map; returns resid, gain, shifted real."""
    best = (np.inf, 1.0, real)
    for a in SHIFT_PX:
        for b in SHIFT_PX:
            y = shift_maps(real[None], torch.tensor([a]), torch.tensor([b]))[0]
            Y, M = roi_c(y), roi_c(model)
            g = float((Y * M).sum() / (M * M).sum())
            r = float(((Y - g * M) ** 2).sum() / (Y * Y).sum())
            if r < best[0]:
                best = (r, g, y)
    return best


def forward_fits() -> dict:
    """Model maps of every real scan at its v2 label (dipole library surrogate and calibrated FEM)."""
    cache = os.path.join(OUT, "_fits.pt")
    if os.path.exists(cache):
        return torch.load(cache, weights_only=False)
    real = load_real(paths.real_path())
    fem = load_compact(os.path.join(paths.data_dir(), "fem_lib_v1.npz"))
    dip = {}
    for f, p in ((5000.0, paths.sim_path(5, 1)), (10000.0, os.path.join(ECTINV_DATA, "sim_10k_v1.npz")),
                 (20000.0, os.path.join(ECTINV_DATA, "sim_20k_v1.npz"))):
        s = load_sim(p)
        dip[f] = LibrarySurrogate(s.raw_hz, s.shape_idx, s.wld, "cpu")
    rows = []
    for i in range(len(real)):
        x = torch.tensor(real.maps[i], dtype=torch.float32)
        k, w, f = int(real.shape_idx[i]), torch.tensor(real.wld[i][None], dtype=torch.float32), float(real.freq[i])
        md = dip[f](torch.tensor([k]), w)[0]
        cal = fold_calibration(int(real.crack_id[i]))
        mf = model_maps(fem, torch.tensor([k]), w, torch.tensor([f]), cal)[0]
        rd, gd, yd = best_fit(md, x)
        rf, gf, yf = best_fit(mf, x)
        rows.append({"i": i, "crack": int(real.crack_id[i]), "scan": int(real.scan[i]), "freq": f, "shape": SHAPES[k],
                     "r_dip": rd, "r_fem": rf, "md": (gd * md).numpy(), "mf": (gf * mf).numpy(), "yd": yd.numpy(),
                     "yf": yf.numpy()})
    # repeat-scan floor at 5 kHz: scan 2 explained by scan 1 of the same crack
    floor = []
    for c in np.unique(real.crack_id):
        a = np.where((real.crack_id == c) & (real.freq == 5000.0))[0]
        floor.append(best_fit(torch.tensor(real.maps[a[0]], dtype=torch.float32), torch.tensor(real.maps[a[1]], dtype=torch.float32))[0])
    out = {"rows": rows, "floor_5k": floor}
    os.makedirs(OUT, exist_ok=True)
    torch.save(out, cache)
    return out


# --------------------------------------------------------------------------- figures
def fig_data_examples(t, theme, fits):
    picks = [(2, "Rectangular W0.7 D2"), (5, "Triangular W0.7 D2"), (7, "Ellipse W0.7 D3"), (9, "Step_R W0.5 D3"), (10, "Step_T W0.5 D3")]
    rows = {(r["crack"], r["scan"], r["freq"]): r for r in fits["rows"]}
    fig, axs = plt.subplots(3, 5, figsize=(11.5, 7.0))
    cm = div_cmap(t)
    for j, (c, name) in enumerate(picks):
        r = rows[(c, 1, 5000.0)]
        v = np.abs(r["yf"]).max()
        for i, (img, lab) in enumerate(((r["yf"], "measured scan"), (r["mf"], f"FEM model  1-R² {r['r_fem']:.2f}"),
                                        (r["md"], f"dipole model  1-R² {r['r_dip']:.2f}"))):
            ax = axs[i, j]
            ax.imshow(img, cmap=cm, vmin=-v, vmax=v, interpolation="nearest")
            ax.add_patch(plt.Rectangle((ROI[1].start - 0.5, ROI[0].start - 0.5), ROI[1].stop - ROI[1].start,
                                       ROI[0].stop - ROI[0].start, fill=False, ec=t["muted"], lw=0.8, ls="--"))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(lab, fontsize=9, color=t["ink2"], fontweight="normal")
            if i == 0:
                ax.text(0.5, 1.2, f"crack {c}: {name}", transform=ax.transAxes, ha="center", fontsize=10,
                        fontweight="semibold", color=t["ink"])
    fig.text(0.5, 0.02, "5 kHz differential maps (32 x 32 Hall array, 0.78 mm pitch); dashed box = crack ROI used for 1-R²; "
             "model maps shown with the best gain and sensor shift", ha="center", color=t["muted"], fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "data_examples", theme)


def fig_forward_fit(t, theme, fits):
    df = pd.DataFrame([{k: v for k, v in r.items() if k in ("freq", "r_dip", "r_fem")} for r in fits["rows"]])
    med = df.groupby("freq").median()
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    x = np.arange(3)
    for off, col, key, lab in ((-0.18, "s1", "r_dip", "dipole (semi-analytic)"), (0.18, "s2", "r_fem", "FEM, calibrated per fold")):
        vals = med[key].values
        ax.bar(x + off, vals, width=0.34, color=t[col], label=lab, zorder=2)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=9, color=t["ink2"])
    fl = float(np.median(fits["floor_5k"]))
    ax.axhline(fl, color=t["muted"], lw=1.2, ls="--")
    ax.text(2.45, fl + 0.015, f"repeat-scan floor (5 kHz) {fl:.2f}", ha="right", fontsize=8.5, color=t["muted"])
    ax.set_xticks(x, ["5 kHz", "10 kHz", "20 kHz"])
    ax.set_ylabel("median ROI 1 - R² at the true label")
    ax.set_ylim(0, max(1.0, med.values.max() + 0.1))
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "forward_fit", theme)


def fig_physics_demo(t, theme):
    dev = torch.device("cpu")
    D = load_sim_data(SimCfg(percent=1.0), dev)
    ck = torch.load(os.path.join(R, "sim_v1", "pinn_aug_p1_s0", "model.pt"), map_location=dev, weights_only=False)
    m = MultitaskCNN(per_class_regression=True)
    m.load_state_dict(ck["state"])
    m.eval()
    un = D.split.unlabeled
    cand = un[(D.shape_idx[un] == SHAPES.index("Triangular")) & (np.abs(D.wld[un, 2] - 2.0) < 0.06) &
              (np.abs(D.wld[un, 0] - 0.9) < 0.06) & (np.abs(D.wld[un, 1] - 12) < 0.6)]
    j = int(cand[0])
    with torch.no_grad():
        lg, reg = m(D.X[j:j + 1])
        p = torch.softmax(lg, 1)[0].numpy()
        wld = D.ts.inverse(reg[0].double().numpy())
        sims = D.surrogate(torch.arange(5), torch.tensor(wld, dtype=torch.float32))
        r = normalised_residual(D.ch0[j][None].expand(5, 32, 32), sims, gain_mode="fixed", use_mask=False).numpy()
    x0 = D.ch0[j].numpy()
    v = np.abs(x0).max()
    cm = div_cmap(t)
    fig = plt.figure(figsize=(12, 3.9))
    gs = fig.add_gridspec(2, 7, width_ratios=[1.25, 0.15, 1, 1, 1, 1, 1], height_ratios=[1, 0.36], hspace=0.28, wspace=0.12)
    xmax = max(1.0, float(r.max())) * 1.35
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(x0, cmap=cm, vmin=-v, vmax=v)
    ax.set_title("unlabelled input map x", fontsize=9.5)
    ax.text(0.5, -0.12, f"(hidden truth: Triangular W{D.wld[j, 0]:.2f} L{D.wld[j, 1]:.0f} D{D.wld[j, 2]:.2f})",
            transform=ax.transAxes, ha="center", fontsize=8, color=t["muted"])
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for k in range(5):
        a = fig.add_subplot(gs[0, 2 + k])
        a.imshow(sims[k].numpy(), cmap=cm, vmin=-v, vmax=v)
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
        w = wld[k]
        a.set_title(f"F_{SHORT[SHAPES[k]]}(θ_k)", fontsize=9.5)
        a.text(0.5, -0.1, f"W{w[0]:.2f} L{w[1]:.1f} D{w[2]:.2f}", transform=a.transAxes, ha="center", fontsize=8, color=t["ink2"])
        b = fig.add_subplot(gs[1, 2 + k])
        b.barh([1], [r[k]], color=t["s1"], height=0.6)
        b.barh([0], [p[k]], color=t["s2"], height=0.6)
        b.set_xlim(0, xmax)
        b.set_yticks([0, 1], ["p_k", "r_k"] if k == 0 else ["", ""])
        b.text(r[k] + 0.03 * xmax, 1, f"{r[k]:.3f}", va="center", fontsize=8, color=t["ink2"])
        b.text(p[k] + 0.03 * xmax, 0, f"{p[k]:.2f}", va="center", fontsize=8, color=t["ink2"])
        b.tick_params(axis="x", labelsize=7.5)
        b.grid(axis="y", visible=False)
    fig.text(0.62, 0.005, f"loss = Σ_k p_k · r_k = {float((p * r).sum()):.3f}      r_k = 1 - R² of x against the forward map of "
             "class k at the network's size θ_k (no label used)", ha="center", fontsize=9, color=t["ink"])
    save(fig, "physics_demo", theme)


def sim_results() -> pd.DataFrame:
    rows = []
    for f in glob.glob(os.path.join(R, "sim_v1", "*", "result.json")):
        r = json.load(open(f))
        c = r["cfg"]
        rows.append({"arm": c["arm"], "p": c["percent"], "seed": c["seed"], "n": r["n_labels"],
                     "acc": r["test_clean"]["acc"] * 100, "acc_noisy": r["test_noisy"]["acc"] * 100,
                     "mae_L": r["test_clean"]["mae_L"], "mae_D": r["test_clean"]["mae_D"], "mae_W": r["test_clean"]["mae_W"]})
    return pd.DataFrame(rows)


def fig_label_efficiency(t, theme, df):
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
    panels = (("acc", "accuracy, clean test (%)"), ("acc_noisy", "accuracy, perturbed test (%)"),
              ("mae_L", "MAE length L (mm)"), ("mae_D", "MAE depth D (mm)"))
    for arm in ("sup", "pseudo", "pinn", "pinn_aug"):
        col, lab, mk = ARM[arm]
        g = df[df.arm == arm].groupby("n")
        for ax, (key, yl) in zip(axs, panels):
            mm, lo, hi = g[key].mean(), g[key].min(), g[key].max()
            ax.fill_between(mm.index, lo, hi, color=t[col], alpha=0.15, lw=0)
            ax.plot(mm.index, mm.values, color=t[col], marker=mk, ms=5, label=lab)
            ax.set_xscale("log")
            ax.set_ylabel(yl)
            ax.set_xlabel("labelled simulated maps")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "label_efficiency", theme)


def fig_legacy_vs_new(t, theme, df):
    d = df[df.p == 1.0]
    arms = ("sup", "pinn_legacy", "pseudo", "pinn", "pinn_aug")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, key, yl in ((axs[0], "acc", "accuracy, clean test (%)"), (axs[1], "mae_L", "MAE length L (mm)")):
        for i, a in enumerate(arms):
            v = d[d.arm == a][key].values
            col, lab, mk = ARM[a]
            ax.scatter(np.full(len(v), i), v, color=t[col], marker=mk, s=40, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=t["ink"], lw=2, zorder=4)
            ax.text(i + 0.3, v.mean(), f"{v.mean():.1f}" if key == "acc" else f"{v.mean():.2f}", va="center",
                    fontsize=9, color=t["ink2"])
        ax.set_xticks(range(len(arms)), ["sup", "legacy\nPINN", "pseudo-\nlabel", "PINN\nclean", "PINN\naugmented"])
        ax.set_xlim(-0.5, len(arms) - 0.2)
        ax.set_ylabel(yl)
        ax.grid(axis="x", visible=False)
    axs[1].set_ylim(0, None)
    fig.suptitle("230 labelled simulated maps (1 %): dots = 3 seeds, bar = mean", fontsize=10, color=t["ink2"])
    fig.tight_layout()
    save(fig, "legacy_vs_new", theme)


def fig_training_curves(t, theme):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
    for arm in ("sup", "pseudo", "pinn_aug"):
        col, lab, mk = ARM[arm]
        hs = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, "sim_v1", f"{arm}_p1_s*", "history.csv")))]
        st = hs[0].step.values
        for ax, key in ((axs[0], "diag_acc"), (axs[1], "diag_mae_L")):
            v = np.stack([h[key].values for h in hs]) * (100 if key == "diag_acc" else 1)
            ax.fill_between(st, v.min(0), v.max(0), color=t[col], alpha=0.15, lw=0)
            ax.plot(st, v.mean(0), color=t[col], marker=mk, ms=4, label=lab)
        if arm == "pinn_aug":
            v = np.stack([h["unl"].values for h in hs]).mean(0)
            on = v > 0  # the physics term is off during the warm-up
            axs[2].plot(st[on], v[on], color=t[col], marker=mk, ms=4, label="physics residual E_p[1-R²] (unlabelled)")
            axs[2].plot(st, np.stack([h["sup"].values for h in hs]).mean(0), color=t["s1"], marker="o", ms=4,
                        label="supervised loss (230 labels)")
    for ax in axs:
        ax.axvspan(0, 1800, color=t["muted"], alpha=0.10, lw=0)
        ax.axvspan(1800, 3600, color=t["muted"], alpha=0.05, lw=0)
        ax.set_xlabel("optimizer step")
    axs[0].text(900, 0.04, "warm-up\n(labels only)", transform=axs[0].get_xaxis_transform(), ha="center", fontsize=8, color=t["muted"])
    axs[0].text(2700, 0.04, "physics\nramp", transform=axs[0].get_xaxis_transform(), ha="center", fontsize=8, color=t["muted"])
    axs[0].set_ylabel("validation accuracy (%) (diagnostic only)")
    axs[1].set_ylabel("validation MAE L (mm)")
    axs[2].set_ylabel("training loss (pinn_aug)")
    axs[2].set_yscale("log")
    axs[0].legend(loc="lower right")
    axs[2].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "training_curves", theme)


# --------------------------------------------------------------------------- real-data figures
def real_runs() -> dict:
    """Crack-level 5 kHz outcomes per pipeline and seed."""
    pipes = {}

    def add(key, files, cls_col, d_col, w_col):
        out = []
        for f in sorted(files):
            df = pd.read_csv(f)
            out.append(pd.DataFrame({"crack": df.crack, "ok": (df.true_class == df[cls_col]).astype(int),
                                     "d_err": (df[d_col] - df.true_D).abs(), "pred_D": df[d_col], "true_D": df.true_D,
                                     "w_err": (df[w_col] - df.true_W).abs()}))
        pipes[key] = out

    add("dipole · sup → ft_sup", glob.glob(os.path.join(R, "real_v1", "sup_p1_s*__ft_sup", "folds.csv")), "pred_class", "pred_D", "pred_W")
    add("dipole · PINN → ft_pinn", glob.glob(os.path.join(R, "real_v1", "pinn_aug_p1_s*__ft_pinn", "folds.csv")), "pred_class", "pred_D", "pred_W")
    # dipole template matching: classes and depths of the label-free fixed-gain LOCO search (scripts/real_physics_check.py);
    # the per-crack width was not stored, so W is left out for this row
    pc = json.load(open(os.path.join(paths.REPO_ROOT, "reports", "04_du_lieu", "real_physics_check.json")))["fixed_gain_loco"]
    td = np.array([1, 2, 3, 1, 2, 3, 3, 3, 3, 3], dtype=float)
    pipes["dipole · template only"] = [pd.DataFrame({"crack": np.arange(1, 11), "ok": [int(a == b) for a, b in zip(pc["pred"], pc["true"])],
                                                    "d_err": np.abs(np.array(pc["pred_D"]) - td), "pred_D": pc["pred_D"],
                                                    "true_D": td, "w_err": np.nan})]
    add("FEM · sup → ft_sup", glob.glob(os.path.join(R, "fem_real_v1", "sup_n230_s*__ft_sup", "folds.csv")), "pred_class_5k", "pred_D_5k", "pred_W_5k")
    add("FEM · PINN → ft_sup", glob.glob(os.path.join(R, "fem_real_v1", "pinn_aug_n230_s*__ft_sup", "folds.csv")), "pred_class_5k", "pred_D_5k", "pred_W_5k")
    add("FEM · PINN → ft_pinn", glob.glob(os.path.join(R, "fem_real_v1", "pinn_aug_n230_s*__ft_pinn", "folds.csv")), "pred_class_5k", "pred_D_5k", "pred_W_5k")
    add("FEM · template only", [os.path.join(R, "fem_real_v1", "physics_only", "folds.csv")], "pred_class_5k", "pred_D_5k", "pred_W_5k")
    return pipes


def pipe_color(t, k):
    if "template" in k:
        return t["muted"], "D"
    if "ft_pinn" in k:
        return t["s2"], "^"
    if "PINN" in k:
        return t["s5"], "s"
    return t["s1"], "o"


def fig_real_results(t, theme, pipes):
    keys = list(pipes)
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    y = np.arange(len(keys))[::-1]
    for ax, metric, xl in ((axs[0], "ok", "crack-level shape accuracy (%)"), (axs[1], "d_err", "MAE depth D (mm)"),
                           (axs[2], "w_err", "MAE width W (mm)")):
        for yi, k in zip(y, keys):
            col, mk = pipe_color(t, k)
            vals = np.array([d[metric].mean() for d in pipes[k]]) * (100 if metric == "ok" else 1)
            if np.isnan(vals).all():
                ax.text(0.45, yi, "not stored", fontsize=8, color=t["muted"], va="center", transform=ax.get_yaxis_transform())
                continue
            ax.scatter(vals, np.full(len(vals), yi) + np.linspace(-0.12, 0.12, len(vals)), color=col, marker=mk, s=34, zorder=3)
            ax.plot([vals.mean()] * 2, [yi - 0.3, yi + 0.3], color=t["ink"], lw=2, zorder=4)
            ax.text(vals.mean(), yi + 0.36, f"{vals.mean():.0f}" if metric == "ok" else f"{vals.mean():.2f}", ha="center",
                    fontsize=8.5, color=t["ink2"])
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
    axs[0].axvline(60, color=t["muted"], ls="--", lw=1)
    axs[0].text(60, len(keys) - 0.35, "1-NN 60 %", fontsize=8, color=t["muted"], ha="center")
    axs[1].axvline(0.60, color=t["muted"], ls="--", lw=1)
    axs[1].text(0.60, len(keys) - 0.35, "median 0.60", fontsize=8, color=t["muted"], ha="center")
    axs[2].axvline(0.06, color=t["muted"], ls="--", lw=1)
    axs[2].text(0.06, len(keys) - 0.35, "median 0.06", fontsize=8, color=t["muted"], ha="left")
    axs[0].set_yticks(y, keys)
    axs[0].set_xlim(0, 100)
    from matplotlib.lines import Line2D
    leg = [Line2D([], [], color=t["s1"], marker="o", ls="", label="no physics"),
           Line2D([], [], color=t["s5"], marker="s", ls="", label="physics in pretraining only"),
           Line2D([], [], color=t["s2"], marker="^", ls="", label="physics in pretraining + fine-tuning"),
           Line2D([], [], color=t["muted"], marker="D", ls="", label="physics only, no learning")]
    fig.legend(handles=leg, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.035))
    fig.text(0.5, 0.005, "real 5 kHz scans, leave-one-crack-out over 10 cracks; dots = seeds (230 simulated labels), "
             "bar = mean; dashed = non-learned baselines", ha="center", fontsize=8.5, color=t["muted"])
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "real_results", theme)


def fig_per_crack(t, theme, pipes):
    real = load_real(paths.real_path())
    names = [f"{c}\n{SHORT[SHAPES[real.shape_idx[real.crack_id == c][0]]]}\nD{real.wld[real.crack_id == c][0, 2]:.0f}"
             f" W{real.wld[real.crack_id == c][0, 0]:.1f}" for c in range(1, 11)]
    keys = list(pipes)
    M = np.array([[np.mean([d.set_index("crack").loc[c, "ok"] for d in pipes[k]]) for c in range(1, 11)] for k in keys])
    fig, ax = plt.subplots(figsize=(11, 4.0))
    cm = LinearSegmentedColormap.from_list("seq", t["seq"])
    ax.imshow(M, cmap=cm, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center", fontsize=8.5,
                    color=t["surface"] if M[i, j] > 0.55 else t["ink"])
    ax.set_xticks(range(10), names, fontsize=8)
    ax.set_yticks(range(len(keys)), keys)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("share of seeds that classify each held-out crack correctly (%), 5 kHz", fontsize=10)
    fig.tight_layout()
    save(fig, "per_crack", theme)


def fig_depth(t, theme, pipes):
    keys = ["dipole · PINN → ft_pinn", "FEM · sup → ft_sup", "FEM · PINN → ft_pinn"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, k in zip(axs, keys):
        col, mk = pipe_color(t, k)
        allp = pd.concat(pipes[k])
        rng = np.random.default_rng(0)
        ax.plot([0.5, 3.5], [0.5, 3.5], color=t["muted"], lw=1, ls="--")
        ax.scatter(allp.true_D + rng.uniform(-0.12, 0.12, len(allp)), allp.pred_D, color=col, marker=mk, s=26, alpha=0.85)
        mae = allp.d_err.mean()
        ax.set_title(f"{k}\nMAE D {mae:.2f} mm", fontsize=9.5)
        ax.set_xlabel("true depth D (mm)")
        ax.set_xticks([1, 2, 3])
        ax.set_xlim(0.5, 3.5)
        ax.set_ylim(0, 3.6)
    axs[0].set_ylabel("predicted depth D (mm)")
    fig.tight_layout()
    save(fig, "depth", theme)


def fig_sensor_chain(t, theme, fits):
    """FEM field -> sensor model -> stored differential map, for crack 2 (Rect W0.7 L10 D2) at 5 kHz."""
    from pfl.physics.forward import probe_transform
    fem = load_compact(os.path.join(paths.data_dir(), "fem_lib_v1.npz"))
    cal = fold_calibration(2)
    k = torch.tensor([SHAPES.index("Rectangular")])
    w = torch.tensor([[0.7, 10.0, 2.0]])
    S, _ = fem.sensor_at(k, w, torch.tensor([cal["delta_5k"]]), torch.tensor([cal["h"]]), torch.zeros(1, 2))
    S = S[0]
    beta = torch.tensor(cal["beta"][5000.0], dtype=torch.complex64)
    V = (beta + S).abs() - beta.abs()
    Dm = probe_transform(V[None], k)[0] * cal["gain"][5000.0]
    row = [r for r in fits["rows"] if r["crack"] == 2 and r["scan"] == 1 and r["freq"] == 5000.0][0]
    panels = ((S.real.numpy(), "Re S = Re dBz/(μ0K)"), (S.imag.numpy(), "Im S"),
              (V.numpy(), "RMS head |β + S| − |β|"), (Dm.numpy(), "difference along y, × gain"),
              (row["yf"], "measured CSV map"))
    cm = div_cmap(t)
    fig, axs = plt.subplots(1, 5, figsize=(13, 3.2))
    for i, (ax, (img, lab)) in enumerate(zip(axs, panels)):
        v = np.abs(img).max()
        ax.imshow(img, cmap=cm, vmin=-v, vmax=v, interpolation="nearest")
        ax.set_title(lab, fontsize=9.5)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if i < 4:
            ax.text(1.06, 0.5, "→", transform=ax.transAxes, ha="center", va="center", fontsize=18,
                    color=t["ink2"], clip_on=False)
    fig.text(0.5, 0.02, f"crack 2 (Rectangular W0.7 L10 D2), 5 kHz, fold-2 calibration: δ = {cal['delta_5k']:.2f} mm, "
             f"h = {cal['h']:.2f} mm, |β| = {abs(cal['beta'][5000.0]):.2f}, arg β = {np.angle(cal['beta'][5000.0]):.2f} rad, "
             f"gain = {cal['gain'][5000.0]:.2f};  1 − R² vs measured = {row['r_fem']:.2f}",
             ha="center", fontsize=8.5, color=t["muted"])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "sensor_chain", theme)


def fig_skin(t, theme):
    """Eddy-current density |j(z)| in the 5 mm plate at the calibrated skin depths, with the real crack depths."""
    T = 5.0
    z = np.linspace(-T, 0, 400)
    d5 = float(pd.read_csv(os.path.join(paths.data_dir(), "fem_folds_v2.csv")).delta_5k.median())
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for col, f, mk in (("s1", 5000.0, "o"), ("s3", 10000.0, "s"), ("s2", 20000.0, "^")):
        delta = d5 * np.sqrt(5000.0 / f)
        kk = (1 + 1j) / delta
        j = np.abs(kk * (np.exp(kk * z) + np.exp(-kk * (z + 2 * T))) / (1 - np.exp(-2 * kk * T)))
        ax.plot(j / j.max(), -z, color=t[col], lw=2, label=f"{int(f / 1000)} kHz, δ = {delta:.2f} mm")
    for dd in (1, 2, 3):
        ax.axhline(dd, color=t["muted"], lw=0.9, ls="--")
        ax.text(1.01, dd, f"D = {dd} mm", va="center", fontsize=8.5, color=t["muted"], transform=ax.get_yaxis_transform())
    ax.set_ylim(T, 0)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("|j(z)| / |j(0)|  (plate current, sheet excitation)")
    ax.set_ylabel("depth below surface (mm)")
    ax.legend(loc="lower right")
    save(fig, "skin_depth", theme)


def main() -> None:
    fits = forward_fits()
    sim = sim_results()
    pipes = real_runs()
    for theme, t in THEMES.items():
        style(t)
        fig_data_examples(t, theme, fits)
        fig_forward_fit(t, theme, fits)
        fig_label_efficiency(t, theme, sim)
        fig_legacy_vs_new(t, theme, sim)
        fig_training_curves(t, theme)
        fig_real_results(t, theme, pipes)
        fig_per_crack(t, theme, pipes)
        fig_depth(t, theme, pipes)
        fig_physics_demo(t, theme)
        fig_sensor_chain(t, theme, fits)
        fig_skin(t, theme)
        print("theme", theme, "done", flush=True)
    summ = {"forward_fit_median": pd.DataFrame([{k: r[k] for k in ("freq", "r_dip", "r_fem")} for r in fits["rows"]])
            .groupby("freq").median().round(4).to_dict(), "repeat_floor_5k": float(np.median(fits["floor_5k"])),
            "pipelines_5k": {k: {"acc": float(np.mean([d.ok.mean() for d in v])), "mae_D": float(np.mean([d.d_err.mean() for d in v])),
                                 "mae_W": float(np.mean([d.w_err.mean() for d in v])), "n": len(v)} for k, v in pipes.items()}}
    with open(os.path.join(OUT, "figure_numbers.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1, ensure_ascii=False)
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
