"""Aggregate the simulation and real-data studies into reports/ (tables + figures).

uv run python scripts/report.py --sim-study sim_v1 --real-study real_v1
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.eval.stats import mcnemar_exact, sign_test  # noqa: E402

ARM_STYLE = {"sup": ("#6b6b6b", "no physics (sup)"), "pseudo": ("#4c8bd6", "pseudo-label SSL (no physics)"),
             "pinn_legacy": ("#c9a227", "legacy PINN (labelled, true class)"), "pinn": ("#e8889a", "PINN (unlabelled physics, clean input)"),
             "pinn_aug": ("#b0233f", "PINN (unlabelled physics, augmented input)")}


def sim_table(study: str) -> pd.DataFrame:
    rows = []
    for f in glob.glob(os.path.join(paths.runs_dir(), study, "*", "result.json")):
        r = json.load(open(f))
        c = r["cfg"]
        row = {"arm": c["arm"], "percent": c["percent"], "seed": c["seed"], "n_labels": r["n_labels"]}
        for k in ("test_clean", "test_noisy"):
            t = "clean" if k == "test_clean" else "noisy"
            row[f"acc_{t}"] = r[k]["acc"]
            for m in ("mae_W", "mae_L", "mae_D"):
                row[f"{m}_{t}"] = r[k][m]
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["percent", "arm", "seed"])


def fmt(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}" if np.isfinite(s) else f"{m:.{d}f}"


def sim_report(df: pd.DataFrame, out: str) -> str:
    cols = ["acc_clean", "mae_W_clean", "mae_L_clean", "mae_D_clean", "acc_noisy", "mae_D_noisy"]
    g = df.groupby(["percent", "n_labels", "arm"])[cols]
    mean, sd, n = g.mean(), g.std(), g.size()
    lines = ["| labels (%) | n labels | arm | seeds | acc clean | MAE W | MAE L | MAE D | acc noisy | MAE D noisy |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for key in mean.index:
        mm, ss = mean.loc[key], sd.loc[key]
        lines.append(f"| {key[0]:g} | {key[1]} | {key[2]} | {n.loc[key]} | " + " | ".join(
            fmt(mm[c] * (100 if c.startswith("acc") else 1), ss[c] * (100 if c.startswith("acc") else 1),
                2 if c.startswith("acc") else 3) for c in cols) + " |")
    # paired by (percent, seed): pinn vs sup
    paired = []
    for (p, s), grp in df.groupby(["percent", "seed"]):
        a = grp.set_index("arm")
        if {"pinn_aug", "sup"} <= set(a.index):
            paired.append({"percent": p, "seed": s, "d_acc": a.loc["pinn_aug", "acc_clean"] - a.loc["sup", "acc_clean"],
                           "d_acc_noisy": a.loc["pinn_aug", "acc_noisy"] - a.loc["sup", "acc_noisy"],
                           "d_mae_D": a.loc["pinn_aug", "mae_D_clean"] - a.loc["sup", "mae_D_clean"],
                           "d_mae_L": a.loc["pinn_aug", "mae_L_clean"] - a.loc["sup", "mae_L_clean"]})
    pdf = pd.DataFrame(paired)
    if len(pdf):
        st = sign_test(pdf.d_acc.values)
        sn = sign_test(pdf.d_acc_noisy.values)
        lines += ["", f"pinn_aug - sup, paired over {len(pdf)} (budget, seed) pairs: clean accuracy higher in {st['pos']}, "
                      f"lower in {st['neg']} (sign test p = {st['p']:.2g}); noisy accuracy higher in {sn['pos']}, lower in "
                      f"{sn['neg']} (p = {sn['p']:.2g}); MAE D lower in {(pdf.d_mae_D < 0).sum()}, MAE L lower in "
                      f"{(pdf.d_mae_L < 0).sum()}."]
    # figure
    fig, axs = plt.subplots(1, 5, figsize=(18, 4.0))
    for arm, (col, lab) in ARM_STYLE.items():
        if arm not in mean.index.get_level_values(2):
            continue
        mm = mean.xs(arm, level=2)
        ss = sd.xs(arm, level=2)
        x = mm.index.get_level_values(1)
        for ax, c, yl in zip(axs, ["acc_clean", "acc_noisy", "mae_W_clean", "mae_L_clean", "mae_D_clean"],
                             ["accuracy, clean test (%)", "accuracy, perturbed test (%)", "MAE W (mm)", "MAE L (mm)",
                              "MAE D (mm)"]):
            k = 100 if c.startswith("acc") else 1
            ax.errorbar(x, mm[c] * k, yerr=np.nan_to_num(ss[c]) * k, color=col, marker="o", ms=4, lw=1.6,
                        capsize=2, label=lab)
            ax.set_xscale("log")
            ax.set_xlabel("number of labelled simulated maps")
            ax.set_ylabel(yl)
            ax.grid(alpha=0.3, lw=0.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(out, "sim_label_efficiency.png"), dpi=160)
    plt.close(fig)
    return "\n".join(lines)


def real_report(study: str, out: str) -> str:
    rows, folds = [], {}
    for f in glob.glob(os.path.join(paths.runs_dir(), study, "*", "summary.json")):
        s = json.load(open(f))
        name = os.path.basename(os.path.dirname(f))
        pre, ft = name.split("__")
        pre_arm, pct, seed = pre.rsplit("_", 2)
        rows.append({"pipeline": f"{pre_arm} ({pct[1:]} %) -> {ft}", "pre_arm": pre_arm, "pct": pct, "ft_arm": ft,
                     "seed": seed, "crack_acc": s["crack_acc"], "mae_W": s["mae_W"], "mae_D": s["mae_D"]})
        folds[(pre_arm, pct, ft, seed)] = pd.read_csv(os.path.join(os.path.dirname(f), "folds.csv"))
    if not rows:
        return "(no real-data runs)"
    df = pd.DataFrame(rows)
    g = df.groupby("pipeline")[["crack_acc", "mae_W", "mae_D"]]
    mean, sd, n = g.mean(), g.std(), g.size()
    lines = ["| pipeline (pretrain -> fine-tune) | seeds | crack acc (10 cracks) | MAE W (mm) | MAE D (mm) |",
             "|---|---|---|---|---|"]
    for k in mean.index:
        lines.append(f"| {k} | {n[k]} | {fmt(mean.loc[k, 'crack_acc'] * 100, sd.loc[k, 'crack_acc'] * 100, 0)} % | "
                     f"{fmt(mean.loc[k, 'mae_W'], sd.loc[k, 'mae_W'])} | {fmt(mean.loc[k, 'mae_D'], sd.loc[k, 'mae_D'])} |")
    bl = os.path.join(paths.REPO_ROOT, "reports", "04_du_lieu", "real_baselines.json")
    if os.path.exists(bl):
        for k, v in json.load(open(bl)).items():
            lines.append(f"| baseline: {k} | - | {v['crack_acc'] * 100:.0f} % | {v['mae_W']:.3f} | {v['mae_D']:.3f} |")
    # paired crack-level comparison, full PINN pipeline vs no-physics pipeline, pooled over seeds
    for pct in sorted({k[1] for k in folds}):
        a_key, b_key = ("pinn_aug", pct, "ft_pinn"), ("sup", pct, "ft_sup")
        ca, cb, per_seed = [], [], []
        for (pa, pc, ft, seed), fa in folds.items():
            if (pa, pc, ft) == a_key and (*b_key, seed) in folds:
                fb = folds[(*b_key, seed)]
                ca += list(fa.true_class == fa.pred_class)
                cb += list(fb.true_class == fb.pred_class)
                per_seed.append(f"seed {seed}: {(fa.true_class == fa.pred_class).sum()} vs {(fb.true_class == fb.pred_class).sum()}")
        if ca:
            t = mcnemar_exact(np.array(ca), np.array(cb))
            lines += ["", f"Full PINN pipeline (pinn_aug -> ft_pinn) vs no-physics pipeline (sup -> ft_sup), {pct[1:]} % "
                          f"sim labels, cracks correct out of 10: {'; '.join(per_seed)}. Over {len(ca)} crack-seed pairs: "
                          f"only PINN correct {t['a_only']}, only no-physics correct {t['b_only']}, exact McNemar "
                          f"p = {t['p']:.2g}. Seeds share the same 10 cracks, so this p is optimistic."]
    df.to_csv(os.path.join(paths.REPO_ROOT, "reports", "04_du_lieu", "real_runs.csv"), index=False)
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-study", default="sim_v1")
    ap.add_argument("--real-study", default="real_v1")
    a = ap.parse_args()
    out = os.path.join(paths.REPO_ROOT, "reports", "03_bao_cao")
    data_out = os.path.join(paths.REPO_ROOT, "reports", "04_du_lieu")
    os.makedirs(data_out, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    df = sim_table(a.sim_study)
    df.to_csv(os.path.join(data_out, "sim_runs.csv"), index=False)
    text = "## A. Simulation, label budget\n\n" + sim_report(df, out) + "\n\n![](sim_label_efficiency.png)\n\n"
    text += "## B. Real 5 kHz, leave-one-crack-out fine-tuning\n\n" + real_report(a.real_study, out) + "\n"
    with open(os.path.join(out, "results.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
