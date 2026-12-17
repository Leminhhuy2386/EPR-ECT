"""Tables for the sim2real study: reports/03_bao_cao/results_sim2real.md (hypotheses of reports/04_du_lieu/prereg_sim2real.md).

uv run python scripts/report_fem.py
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pfl import paths  # noqa: E402
from pfl.data.real import load_real  # noqa: E402
from pfl.eval.stats import mcnemar_exact, sign_test  # noqa: E402

R = paths.runs_dir()


def fmt(m, s, d=3, k=1.0):
    return f"{m * k:.{d}f} ± {s * k:.{d}f}" if np.isfinite(s) else f"{m * k:.{d}f}"


def sim_table() -> str:
    rows = []
    for f in glob.glob(os.path.join(R, "fem_v1", "*", "result.json")):
        r = json.load(open(f))
        t = r["test"]
        rows.append({"arm": r["cfg"]["arm"], "n": r["cfg"]["n_labels"], "seed": r["cfg"]["seed"], "acc": t["acc"],
                     "acc_5k": t["acc_5k"], "acc_10k": t["acc_10k"], "acc_20k": t["acc_20k"],
                     "mae_W": t["mae_W"], "mae_L": t["mae_L"], "mae_D": t["mae_D"]})
    if not rows:
        return "(no runs)"
    df = pd.DataFrame(rows)
    g = df.groupby(["n", "arm"])
    m, s, c = g.mean(numeric_only=True), g.std(numeric_only=True), g.size()
    out = ["| labels | arm | seeds | accuracy (%) | 5 / 10 / 20 kHz (%) | MAE W | MAE L | MAE D |", "|---|---|---|---|---|---|---|---|"]
    for k in m.index:
        a = m.loc[k]
        out.append(f"| {k[0]} | {k[1]} | {c[k]} | {fmt(a.acc, s.loc[k, 'acc'], 2, 100)} | "
                   f"{a.acc_5k * 100:.1f} / {a.acc_10k * 100:.1f} / {a.acc_20k * 100:.1f} | "
                   f"{fmt(a.mae_W, s.loc[k, 'mae_W'])} | {fmt(a.mae_L, s.loc[k, 'mae_L'])} | {fmt(a.mae_D, s.loc[k, 'mae_D'])} |")
    return "\n".join(out)


def baselines() -> dict:
    """Median and 1-NN (same frequency, centred ROI maps), crack level, all scans and 5 kHz only."""
    r = load_real(paths.real_path())
    m = r.maps[:, 10:22, 4:28]
    m = (m - m.mean((1, 2), keepdims=True)).reshape(len(m), -1)
    out = {}
    for tag in ("all", "5k"):
        res = {"median": [], "1nn": []}
        for c in np.unique(r.crack_id):
            tr = np.where(r.crack_id != c)[0]
            te = np.where(r.crack_id == c)[0]
            if tag == "5k":
                te = te[r.freq[te] == 5000.0]
            tc, tw = r.shape_idx[te][0], r.wld[te][0]
            crack_w = np.array([r.wld[r.crack_id == k][0] for k in np.unique(r.crack_id[tr])])
            res["median"].append((np.nan, *np.abs(np.median(crack_w, 0) - tw)))
            votes, ws = np.zeros(5), []
            for i in te:
                cand = tr[r.freq[tr] == r.freq[i]]
                j = cand[np.argmin(((m[cand] - m[i]) ** 2).sum(1))]
                votes[r.shape_idx[j]] += 1
                ws.append(r.wld[j])
            res["1nn"].append((int(np.argmax(votes) == tc), *np.abs(np.median(ws, 0) - tw)))
        for k, v in res.items():
            v = np.array(v, dtype=float)
            out[(k, tag)] = {"crack_acc": v[:, 0].mean(), "mae_W": v[:, 1].mean(), "mae_L": v[:, 2].mean(), "mae_D": v[:, 3].mean()}
    return out


def real_tables() -> tuple[str, pd.DataFrame, dict]:
    rows, folds = [], {}
    for f in glob.glob(os.path.join(R, "fem_real_v1", "*", "summary.json")):
        s = json.load(open(f))
        name = os.path.basename(os.path.dirname(f))
        if name == "physics_only":
            pa, n, seed, ft = "-", 0, 0, "physics_only"
        else:
            pre, ft = name.split("__")
            pa, n, seed = pre.rsplit("_", 2)
            n, seed = int(n[1:]), int(seed[1:])
        rows.append({"pre": pa, "n": n, "seed": seed, "ft": ft, **{k: v for k, v in s.items() if k.startswith(("crack", "mae"))}})
        folds[(pa, n, ft, seed)] = pd.read_csv(os.path.join(os.path.dirname(f), "folds.csv"))
    df = pd.DataFrame(rows)
    out = []
    for tag, title in (("all", "all 40 scans (4 per crack)"), ("5k", "5 kHz scans only (comparable with the dipole study)")):
        out += [f"\n**Crack level, {title}**\n", "| pretraining (labels) -> fine-tuning | seeds | crack accuracy | MAE W | MAE L | MAE D |",
                "|---|---|---|---|---|---|"]
        g = df.groupby(["pre", "n", "ft"])
        m, s, c = g.mean(numeric_only=True), g.std(numeric_only=True), g.size()
        for k in m.index:
            label = "FEM template matching, no learning" if k[2] == "physics_only" else f"{k[0]} ({k[1]}) -> {k[2]}"
            out.append(f"| {label} | {c[k]} | {fmt(m.loc[k, f'crack_acc_{tag}'], s.loc[k, f'crack_acc_{tag}'], 0, 100)} % | "
                       f"{fmt(m.loc[k, f'mae_W_{tag}'], s.loc[k, f'mae_W_{tag}'])} | {fmt(m.loc[k, f'mae_L_{tag}'], s.loc[k, f'mae_L_{tag}'], 2)} | "
                       f"{fmt(m.loc[k, f'mae_D_{tag}'], s.loc[k, f'mae_D_{tag}'])} |")
        for (b, t), v in baselines().items():
            if t == tag:
                acc = "-" if np.isnan(v["crack_acc"]) else f"{v['crack_acc'] * 100:.0f} %"
                out.append(f"| baseline: {b} | - | {acc} | {v['mae_W']:.3f} | {v['mae_L']:.2f} | {v['mae_D']:.3f} |")
    return "\n".join(out), df, folds


def paired(folds: dict, a: tuple, b: tuple, tag: str) -> str:
    ca, cb, dd, per = [], [], [], []
    for (pa, n, ft, seed), fa in folds.items():
        if (pa, n, ft) == a and (b[0], b[1], b[2], seed) in folds:
            fb = folds[(b[0], b[1], b[2], seed)]
            ka, kb = fa.true_class == fa[f"pred_class_{tag}"], fb.true_class == fb[f"pred_class_{tag}"]
            ca += list(ka)
            cb += list(kb)
            dd += list((fa[f"pred_D_{tag}"] - fa.true_D).abs() - (fb[f"pred_D_{tag}"] - fb.true_D).abs())
            per.append(f"s{seed}: {ka.sum()} vs {kb.sum()}")
    if not ca:
        return f"{a} vs {b}: no pairs"
    t = mcnemar_exact(np.array(ca), np.array(cb))
    st = sign_test(-np.array(dd))
    return (f"{a[0]} ({a[1]}) -> {a[2]} vs {b[0]} ({b[1]}) -> {b[2]} [{tag}]: cracks correct {'; '.join(per)}; "
            f"only A correct {t['a_only']}, only B {t['b_only']}, exact McNemar p = {t['p']:.2g}; "
            f"|D error| smaller for A in {st['pos']}, larger in {st['neg']} of {len(dd)} crack-seed pairs (sign test p = {st['p']:.2g}).")


def main() -> None:
    text = ["# Sim2real results (FEM)", "", "Pre-registration: `reports/04_du_lieu/prereg_sim2real.md` (sha256 in `prereg/ledger.jsonl`).", "",
            "## Simulation test set (FEM-synthesised, 3000 maps, all frequencies)", "", sim_table(), "", "## Real scans, leave-one-crack-out"]
    tables, df, folds = real_tables()
    text.append(tables)
    text += ["", "## Hypothesis tests", ""]
    for n in sorted(df.n.unique()):
        if n == 0:
            continue
        for tag in ("all", "5k"):
            text.append("- H2 " + paired(folds, ("pinn_aug", n, "ft_pinn"), ("sup", n, "ft_sup"), tag))
            text.append("- secondary " + paired(folds, ("pinn_aug", n, "ft_pinn_kl"), ("sup", n, "ft_sup"), tag))
    out = os.path.join(paths.REPO_ROOT, "reports", "03_bao_cao", "results_sim2real.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
