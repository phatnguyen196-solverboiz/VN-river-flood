"""Hydrological metrics: NSE, KGE, RelMAE, extreme flood F1/CSI, and interval coverage."""
from __future__ import annotations

import numpy as np


def _threshold_scores(y_true: np.ndarray, y_pred: np.ndarray, thr: float) -> dict[str, float]:
    yt = y_true >= thr
    yp = y_pred >= thr
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    csi = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0  # Threat Score / CSI
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "csi": round(csi, 4),
        "support": int(np.sum(yt)),
    }


def evaluate_hydro(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    q90_thr: float,
    q95_thr: float,
    y_low: np.ndarray | None = None,
    y_high: np.ndarray | None = None,
) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mean_y = float(np.mean(yt))
    rel_mae = mae / mean_y if mean_y > 0 else 0.0

    # Nash-Sutcliffe Efficiency (NSE)
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - mean_y) ** 2))
    nse = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Kling-Gupta Efficiency (KGE): combines correlation (r), variability (alpha), bias (beta)
    std_t = float(np.std(yt))
    std_p = float(np.std(yp))
    r = float(np.corrcoef(yt, yp)[0, 1]) if std_t > 0 and std_p > 0 else 0.0
    alpha = std_p / std_t if std_t > 0 else 0.0
    beta = float(np.mean(yp)) / mean_y if mean_y > 0 else 0.0
    kge = 1.0 - float(np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))

    s90 = _threshold_scores(yt, yp, q90_thr)
    s95 = _threshold_scores(yt, yp, q95_thr)

    out: dict[str, float] = {
        "n": int(len(yt)),
        "mae": round(mae, 1),
        "rmse": round(rmse, 1),
        "rel_mae_pct": round(100.0 * rel_mae, 2),
        "nse": round(nse, 4),
        "kge": round(kge, 4),
        "kge_alpha": round(alpha, 3),
        "kge_beta": round(beta, 3),
        "q90_f1": s90["f1"],
        "q90_csi": s90["csi"],
        "q95_precision": s95["precision"],
        "q95_recall": s95["recall"],
        "q95_f1": s95["f1"],
        "q95_csi": s95["csi"],
        "q95_support": s95["support"],
    }
    if y_low is not None and y_high is not None:
        lo = np.asarray(y_low, dtype=float)
        hi = np.asarray(y_high, dtype=float)
        out["coverage_80"] = round(float(np.mean((yt >= lo) & (yt <= hi))), 4)
        out["width_mean"] = round(float(np.mean(hi - lo)), 1)
    return out
