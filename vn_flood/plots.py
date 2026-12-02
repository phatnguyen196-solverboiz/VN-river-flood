"""Hydrological evaluation figures saved into reports/figures/."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import DEFAULT_DATA_DIR, DEFAULT_REPORTS_DIR  # noqa: E402

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def _plot_horizon_ablation(metrics: dict, out: Path) -> Path:
    basins = list(metrics["basins"].items())
    fig, axes = plt.subplots(1, len(basins), figsize=(13.5, 4.3), sharey=False)
    if len(basins) == 1:
        axes = [axes]

    for ax, (_bid, bres) in zip(axes, basins, strict=True):
        hs = sorted(bres["horizons"], key=int)
        x = [int(h) for h in hs]
        p_nse = [bres["horizons"][h]["models"]["persistence"]["nse"] for h in hs]
        l_nse = [bres["horizons"][h]["models"]["lgbm_local"]["nse"] for h in hs]
        s_nse = [bres["horizons"][h]["models"]["lgbm_spatial"]["nse"] for h in hs]

        ax.plot(x, p_nse, "o--", color="#9ca3af", lw=1.6, label="Persistence")
        ax.plot(x, l_nse, "s-", color="#60a5fa", lw=1.8, label="LightGBM (Local only)")
        ax.plot(x, s_nse, "D-", color="#1d4ed8", lw=2.2, label="LightGBM (+ Upstream Spatial)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"+{h}d" for h in hs])
        ax.set_title(bres["label"])
        ax.set_ylabel("Nash-Sutcliffe Efficiency (NSE)")
        ax.set_ylim(min(0.0, min(p_nse) - 0.1), 1.03)
    axes[0].legend(frameon=False, loc="lower left", fontsize=8.5)
    fig.suptitle("Spatial-Temporal Ablation: Value of Upstream Gauges & Headwater Rainfall", y=1.02)
    p = out / "horizon_nse_ablation.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def _plot_yagi_hydrograph(data_dir: Path, out: Path) -> Path | None:
    oof_p = data_dir / "oof_red_river_h3.parquet"
    if not oof_p.exists():
        return None
    df = duckdb.sql(f"SELECT * FROM read_parquet('{oof_p.as_posix()}')").df()
    sub = df[(df["target_dt"] >= "2024-08-15") & (df["target_dt"] <= "2024-10-15")].sort_values(
        "target_dt"
    )
    if len(sub) < 10:
        return None

    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    ax.fill_between(
        sub["target_dt"], sub["cqr_p10"], sub["cqr_p90"],
        color="#93c5fd", alpha=0.35, label="CQR Calibrated P10–P90"
    )
    ax.plot(sub["target_dt"], sub["target_q"], color="#111827", lw=2.0, label="Observed Discharge")
    ax.plot(
        sub["target_dt"], sub["pred_lgbm_spatial"], color="#1d4ed8", lw=1.7, ls="--",
        label="Spatial LightGBM (+3d lead)"
    )
    ax.plot(
        sub["target_dt"], sub["pred_persistence"], color="#9ca3af", lw=1.2, ls=":",
        label="Persistence (+3d)"
    )
    q95 = float(sub["q95_thr"].iloc[0])
    ax.axhline(
        q95, color="#dc2626", ls="--", lw=1.1, label=f"Basin Q95 Flood ({q95:,.0f} m³/s)"
    )
    ax.set_ylabel("River Discharge (m³/s)")
    ax.set_title("Red River (Hà Nội) — Typhoon Yagi Extreme Flood (Sep 2024), +3d Lead Forecast")
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.5)
    fig.autofmt_xdate()
    p = out / "yagi_2024_red_river.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def _plot_mekong_routing(data_dir: Path, out: Path) -> Path | None:
    oof_p = data_dir / "oof_mekong_h5.parquet"
    if not oof_p.exists():
        return None
    df = duckdb.sql(f"SELECT * FROM read_parquet('{oof_p.as_posix()}')").df()
    sub = df[(df["target_dt"] >= "2024-07-01") & (df["target_dt"] <= "2024-11-30")].sort_values(
        "target_dt"
    )
    if len(sub) < 20:
        return None

    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    ax.fill_between(
        sub["target_dt"], sub["cqr_p10"], sub["cqr_p90"],
        color="#a7f3d0", alpha=0.4, label="CQR Calibrated P10–P90"
    )
    ax.plot(sub["target_dt"], sub["target_q"], color="#111827", lw=2.0, label="Tân Châu Observed")
    ax.plot(
        sub["target_dt"], sub["pred_lgbm_spatial"], color="#047857", lw=1.7, ls="--",
        label="Spatial LightGBM (+5d lead)"
    )
    ax.plot(
        sub["dt"], sub["up_q_now"], color="#f59e0b", lw=1.3, alpha=0.85,
        label="Upstream Kratie (origin day t)"
    )
    ax.set_ylabel("River Discharge (m³/s)")
    ax.set_title("Mekong River (Tân Châu) — 2024 Flood (+5d Forecast & Kratie Routing)")
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=8.5)
    fig.autofmt_xdate()
    p = out / "mekong_2024_routing.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def _plot_cqr_and_drivers(metrics: dict, out: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))

    # Left: Raw quantile vs Conformal CQR coverage across basins at +3d and +5d
    labels, raw_covs, cqr_covs = [], [], []
    for _bid, bres in metrics["basins"].items():
        short = bres["label"].split(" (")[0]
        for h in ("3", "5"):
            if h not in bres["horizons"]:
                continue
            labels.append(f"{short}\n+{h}d")
            raw_m = bres["horizons"][h]["models"]["lgbm_spatial_raw_q"]
            cqr_m = bres["horizons"][h]["models"]["lgbm_spatial"]
            raw_covs.append(100.0 * raw_m["coverage_80"])
            cqr_covs.append(100.0 * cqr_m["coverage_80"])

    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, raw_covs, width=w, color="#93c5fd", label="Raw Quantile (P10–P90)")
    ax1.bar(x + w / 2, cqr_covs, width=w, color="#1d4ed8", label="Split CQR Calibrated")
    ax1.axhline(80.0, color="#dc2626", ls="--", lw=1.3, label="Target Coverage (80%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Empirical Coverage (%)")
    ax1.set_ylim(50, 95)
    ax1.set_title("Uncertainty Calibration: Raw Quantile vs Split CQR")
    ax1.legend(frameon=False, fontsize=8.5)

    # Right: Top features for Red River +3d colored by Local vs Upstream
    red = metrics["basins"].get("red_river") or next(iter(metrics["basins"].values()))
    hr3 = red["horizons"].get("3") or next(iter(red["horizons"].values()))
    feats = hr3["top_features"][:12][::-1]
    names = [f["feature"] for f in feats]
    vals = [f["gain_pct"] for f in feats]
    cols = ["#ea580c" if f["group"] == "upstream" else "#2563eb" for f in feats]
    ax2.barh(names, vals, color=cols)
    ax2.set_xlabel("LightGBM Gain Share (%)")
    ax2.set_title(f"{red['label']} (+3d) — Orange: Upstream | Blue: Local")

    p = out / "cqr_calibration_and_drivers.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def generate_all_plots(
    data_dir: Path = DEFAULT_DATA_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> list[Path]:
    reports_dir = Path(reports_dir)
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((reports_dir / "metrics.json").read_text("utf-8"))

    paths = [
        _plot_horizon_ablation(metrics, fig_dir),
        _plot_cqr_and_drivers(metrics, fig_dir),
    ]
    for fn in (_plot_yagi_hydrograph, _plot_mekong_routing):
        p = fn(Path(data_dir), fig_dir)
        if p:
            paths.append(p)
    return paths
