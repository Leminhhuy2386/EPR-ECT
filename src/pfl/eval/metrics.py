"""Metrics. One implementation for every model, protocol and report."""

from __future__ import annotations

import numpy as np

TARGETS = ("W", "L", "D")


def classification(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 5) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    acc = float((y_true == y_pred).mean()) if len(y_true) else float("nan")
    recalls = [float((y_pred[y_true == c] == c).mean()) for c in range(n_classes) if (y_true == c).any()]
    f1s = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"acc": acc, "balanced_acc": float(np.mean(recalls)) if recalls else float("nan"),
            "f1_macro": float(np.mean(f1s)) if f1s else float("nan"), "n": int(len(y_true))}


def regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MAE / RMSE / bias per target (mm) and R^2 where the target varies."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    out = {}
    err = y_pred - y_true
    for j, t in enumerate(TARGETS):
        e = err[:, j]
        out[f"mae_{t}"] = float(np.abs(e).mean())
        out[f"rmse_{t}"] = float(np.sqrt((e ** 2).mean()))
        out[f"bias_{t}"] = float(e.mean())
        var = float(((y_true[:, j] - y_true[:, j].mean()) ** 2).mean())
        out[f"r2_{t}"] = float(1 - (e ** 2).mean() / var) if var > 0 else float("nan")
    out["mae_mean"] = float(np.mean([out[f"mae_{t}"] for t in TARGETS]))
    return out


def per_crack_aggregate(crack_id: np.ndarray, class_scores: np.ndarray | None,
                        pred_class: np.ndarray | None, pred_wld: np.ndarray) -> tuple:
    """Combine the scans of each crack: class by summed scores (or majority vote), sizes by median.

    class_scores: (N, C) log-probabilities or similarity scores to sum; if None, majority of
    pred_class with ties broken by the lowest class index.
    """
    cracks = np.unique(crack_id)
    cls = np.empty(len(cracks), dtype=np.int64)
    wld = np.empty((len(cracks), 3))
    for i, c in enumerate(cracks):
        sel = crack_id == c
        if class_scores is not None:
            cls[i] = int(np.argmax(class_scores[sel].sum(0)))
        else:
            cls[i] = int(np.argmax(np.bincount(pred_class[sel], minlength=5)))
        wld[i] = np.median(pred_wld[sel], axis=0)
    return cracks, cls, wld
