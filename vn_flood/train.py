"""Per-basin walk-forward training, spatial & log1p ablations, and CQR calibration."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    BASINS,
    DEFAULT_DATA_DIR,
    DEFAULT_MODELS_DIR,
    DEFAULT_REPORTS_DIR,
    HORIZONS,
    BasinSpec,
)
from .features import build_basin_features, load_unified_tables
from .metrics import evaluate_hydro
from .splits import annual_walk_forward_splits

log = logging.getLogger("vn_flood.train")


def _make_lgbm(
    objective: str = "regression",
    alpha: float | None = None,
    n_estimators: int = 300,
) -> lgb.LGBMRegressor:
    params: dict[str, Any] = {
        "objective": objective,
        "n_estimators": n_estimators,
        "learning_rate": 0.04,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
    }
    if alpha is not None:
        params["alpha"] = alpha
    return lgb.LGBMRegressor(**params)


def _make_ridge() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10.0)),
    ])


def _cqr_margin(y_cal_z: np.ndarray, lo_cal_z: np.ndarray, hi_cal_z: np.ndarray,
                alpha: float = 0.20) -> float:
    """Split Conformalized Quantile Regression (Romano et al., 2019) margin in log1p space."""
    scores = np.maximum(lo_cal_z - y_cal_z, y_cal_z - hi_cal_z)
    n = len(scores)
    if n < 10:
        return 0.0
    level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / n))
    return float(np.quantile(scores, level))


def evaluate_basin_horizon(
    q_df: pd.DataFrame,
    r_df: pd.DataFrame,
    spec: BasinSpec,
    horizon: int,
    models_dir: Path,
    data_dir: Path,
    eval_years: int = 6,
    save_model: bool = True,
) -> dict[str, Any]:
    df, all_cols, local_cols = build_basin_features(q_df, r_df, spec, horizon=horizon)
    folds = annual_walk_forward_splits(df, horizon=horizon, eval_years=eval_years)
    log.info(
        "%s +%dd: %d rows, %d features (%d local, %d upstream), %d folds",
        spec.basin_id,
        horizon,
        len(df),
        len(all_cols),
        len(local_cols),
        len(all_cols) - len(local_cols),
        len(folds),
    )

    oof_frames: list[pd.DataFrame] = []
    importances = np.zeros(len(all_cols), dtype=float)
    yearly_rows: list[dict[str, Any]] = []

    for f in folds:
        tr = df.loc[f.train_idx]
        va = df.loc[f.val_idx]
        fit_df = df.loc[f.fit_idx]
        cal_df = df.loc[f.cal_idx]

        y_tr = tr["target_q"].to_numpy()
        z_tr = np.log1p(np.clip(y_tr, 0.0, None))
        y_va = va["target_q"].to_numpy()

        # Leak-free flood thresholds computed ONLY on training fold
        q90_thr = float(np.quantile(y_tr, 0.90))
        q95_thr = float(np.quantile(y_tr, 0.95))

        # 1. Ridge (log1p space, all features)
        ridge = _make_ridge().fit(tr[all_cols], z_tr)
        p_ridge = np.expm1(np.clip(ridge.predict(va[all_cols]), 0.0, 12.0))

        # 2. LightGBM raw target (ablation: no log1p transform)
        m_raw = _make_lgbm("regression", n_estimators=300).fit(tr[all_cols], y_tr)
        p_raw = np.clip(m_raw.predict(va[all_cols]), 0.0, None)

        # 3. LightGBM local-only (ablation: no upstream gauges or headwater rain)
        m_loc = _make_lgbm("regression", n_estimators=300).fit(tr[local_cols], z_tr)
        p_loc = np.expm1(np.clip(m_loc.predict(va[local_cols]), 0.0, 12.0))

        # 4. LightGBM full spatial-temporal (log1p space)
        m_spa = _make_lgbm("regression", n_estimators=300).fit(tr[all_cols], z_tr)
        p_spa = np.expm1(np.clip(m_spa.predict(va[all_cols]), 0.0, 12.0))
        importances += m_spa.booster_.feature_importance(importance_type="gain") / len(folds)

        # 5. Quantile models (raw vs Split CQR in log1p space)
        z_fit = np.log1p(np.clip(fit_df["target_q"].to_numpy(), 0.0, None))
        z_cal = np.log1p(np.clip(cal_df["target_q"].to_numpy(), 0.0, None))
        m_lo = _make_lgbm("quantile", alpha=0.10, n_estimators=220).fit(fit_df[all_cols], z_fit)
        m_hi = _make_lgbm("quantile", alpha=0.90, n_estimators=220).fit(fit_df[all_cols], z_fit)

        lo_cal = m_lo.predict(cal_df[all_cols])
        hi_cal = np.maximum(m_hi.predict(cal_df[all_cols]), lo_cal)
        margin = _cqr_margin(z_cal, lo_cal, hi_cal, alpha=0.20)

        lo_va_z = m_lo.predict(va[all_cols])
        hi_va_z = np.maximum(m_hi.predict(va[all_cols]), lo_va_z)
        raw_lo = np.expm1(np.clip(lo_va_z, 0.0, 12.0))
        raw_hi = np.expm1(np.clip(hi_va_z, 0.0, 12.0))
        cqr_lo = np.expm1(np.clip(lo_va_z - margin, 0.0, 12.0))
        cqr_hi = np.expm1(np.clip(hi_va_z + margin, 0.0, 12.0))

        fold_df = va[
            ["basin", "dt", "target_dt", "q_now", "up_q_now", "up_fc_rain_sum_h", "target_q"]
        ].copy()
        fold_df["fold_year"] = f.val_year
        fold_df["q90_thr"] = q90_thr
        fold_df["q95_thr"] = q95_thr
        fold_df["pred_persistence"] = va["baseline_persistence"].to_numpy()
        fold_df["pred_ridge"] = p_ridge
        fold_df["pred_lgbm_raw"] = p_raw
        fold_df["pred_lgbm_local"] = p_loc
        fold_df["pred_lgbm_spatial"] = p_spa
        fold_df["raw_p10"] = raw_lo
        fold_df["raw_p90"] = raw_hi
        fold_df["cqr_p10"] = cqr_lo
        fold_df["cqr_p90"] = cqr_hi
        oof_frames.append(fold_df)

        ym = evaluate_hydro(y_va, p_spa, q90_thr, q95_thr, cqr_lo, cqr_hi)
        yp = evaluate_hydro(y_va, fold_df["pred_persistence"], q90_thr, q95_thr)
        yearly_rows.append({
            "year": f.val_year,
            "persistence_nse": yp["nse"],
            "spatial_nse": ym["nse"],
            "spatial_kge": ym["kge"],
            "q95_f1": ym["q95_f1"],
            "coverage_80": ym["coverage_80"],
            "max_actual": round(float(np.max(y_va)), 1),
        })

    oof = pd.concat(oof_frames, ignore_index=True)
    y_all = oof["target_q"].to_numpy()
    # Reference thresholds for aggregate reporting = median fold thresholds (strictly historical)
    q90_ref = float(oof["q90_thr"].median())
    q95_ref = float(oof["q95_thr"].median())

    models_eval = {
        "persistence": evaluate_hydro(y_all, oof["pred_persistence"], q90_ref, q95_ref),
        "ridge": evaluate_hydro(y_all, oof["pred_ridge"], q90_ref, q95_ref),
        "lgbm_raw": evaluate_hydro(y_all, oof["pred_lgbm_raw"], q90_ref, q95_ref),
        "lgbm_local": evaluate_hydro(y_all, oof["pred_lgbm_local"], q90_ref, q95_ref),
        "lgbm_spatial_raw_q": evaluate_hydro(
            y_all, oof["pred_lgbm_spatial"], q90_ref, q95_ref, oof["raw_p10"], oof["raw_p90"]
        ),
        "lgbm_spatial": evaluate_hydro(
            y_all, oof["pred_lgbm_spatial"], q90_ref, q95_ref, oof["cqr_p10"], oof["cqr_p90"]
        ),
    }

    total_gain = float(np.sum(importances)) or 1.0
    local_set = set(local_cols)
    top_features = sorted(
        [
            {
                "feature": col,
                "group": "local" if col in local_set else "upstream",
                "gain_pct": round(100.0 * float(g) / total_gain, 2),
            }
            for col, g in zip(all_cols, importances, strict=True)
        ],
        key=lambda x: x["gain_pct"],
        reverse=True,
    )
    upstream_gain_share = round(
        sum(f["gain_pct"] for f in top_features if f["group"] == "upstream"), 2
    )

    oof_out = Path(data_dir) / f"oof_{spec.basin_id}_h{horizon}.parquet"
    oof_out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("_oof", oof)
    con.execute(f"COPY _oof TO '{oof_out.as_posix()}' (FORMAT parquet)")

    if save_model:
        y_full = df["target_q"].to_numpy()
        z_full = np.log1p(np.clip(y_full, 0.0, None))
        final_point = _make_lgbm("regression", n_estimators=300).fit(df[all_cols], z_full)
        # Final CQR calibrated on last 365 days
        cutoff = df["dt"].max() - pd.Timedelta(days=365)
        purge = pd.Timedelta(days=horizon)
        f_sub = df[df["dt"] <= cutoff - purge]
        c_sub = df[df["dt"] > cutoff]
        if len(f_sub) >= 100 and len(c_sub) >= 30:
            z_f = np.log1p(np.clip(f_sub["target_q"].to_numpy(), 0.0, None))
            z_c = np.log1p(np.clip(c_sub["target_q"].to_numpy(), 0.0, None))
            final_lo = _make_lgbm("quantile", alpha=0.10, n_estimators=220).fit(f_sub[all_cols], z_f)
            final_hi = _make_lgbm("quantile", alpha=0.90, n_estimators=220).fit(f_sub[all_cols], z_f)
            lo_c = final_lo.predict(c_sub[all_cols])
            hi_c = np.maximum(final_hi.predict(c_sub[all_cols]), lo_c)
            cqr_m = _cqr_margin(z_c, lo_c, hi_c, alpha=0.20)
        else:
            final_lo = _make_lgbm("quantile", alpha=0.10, n_estimators=220).fit(df[all_cols], z_full)
            final_hi = _make_lgbm("quantile", alpha=0.90, n_estimators=220).fit(df[all_cols], z_full)
            cqr_m = 0.0

        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "basin": spec.basin_id,
                "horizon": horizon,
                "feature_cols": all_cols,
                "point": final_point,
                "p10": final_lo,
                "p90": final_hi,
                "cqr_margin_z": cqr_m,
                "q90_thr": float(np.quantile(y_full, 0.90)),
                "q95_thr": float(np.quantile(y_full, 0.95)),
                "trained_through": str(df["dt"].max().date()),
            },
            models_dir / f"{spec.basin_id}_h{horizon}.joblib",
        )

    return {
        "basin": spec.basin_id,
        "label": spec.label,
        "horizon": horizon,
        "rows": int(len(df)),
        "eval_years": [f.val_year for f in folds],
        "q90_thr": round(q90_ref, 1),
        "q95_thr": round(q95_ref, 1),
        "models": models_eval,
        "yearly": yearly_rows,
        "upstream_gain_share_pct": upstream_gain_share,
        "top_features": top_features[:15],
    }


def _render_report(results: dict[str, Any]) -> str:
    lines = [
        "# Hydrological Evaluation Report — Vietnam River Flood Forecasting",
        "",
        "Validation: **Annual Purged Expanding-Window Walk-Forward CV** "
        "(6 full flood years `2021–2026`, `horizon`-day purge gap, training-fold-only Q90/Q95 thresholds).",
        "",
        "## 1. Model & Spatial Ablation Summary (+3d & +5d Lead Times)",
        "",
        "| Basin | Horizon | Model | NSE | KGE | RelMAE | Flood F1 (≥Q95) | CSI (≥Q95) | Raw Cov80 | **CQR Cov80** |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _b_id, b_res in results["basins"].items():
        lbl = b_res["label"]
        for h_str in ("3", "5"):
            if h_str not in b_res["horizons"]:
                continue
            hr = b_res["horizons"][h_str]
            raw_cov = f"{100 * hr['models']['lgbm_spatial_raw_q']['coverage_80']:.1f}%"
            for m_name in ("persistence", "ridge", "lgbm_raw", "lgbm_local", "lgbm_spatial"):
                m = hr["models"][m_name]
                bold = "**" if m_name == "lgbm_spatial" else ""
                cqr_cov = f"**{100 * m['coverage_80']:.1f}%**" if m_name == "lgbm_spatial" else "—"
                rc = raw_cov if m_name == "lgbm_spatial" else "—"
                lines.append(
                    f"| {lbl} | +{h_str}d | {bold}{m_name}{bold} | {bold}{m['nse']:.3f}{bold} | "
                    f"{m['kge']:.3f} | {m['rel_mae_pct']:.1f}% | {m['q95_f1']:.3f} | "
                    f"{m['q95_csi']:.3f} | {rc} | {cqr_cov} |"
                )

    lines += [
        "",
        "## 2. Full Horizon Progression — Spatial LightGBM vs Persistence",
        "",
        "| Basin | Horizon | Persistence NSE | **Spatial NSE** | Local-only NSE | Spatial KGE | Upstream Gain Share | Q95 Flood F1 | CQR Cov80 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b_res in results["basins"].values():
        lbl = b_res["label"]
        for h_str, hr in b_res["horizons"].items():
            mp = hr["models"]["persistence"]
            ml = hr["models"]["lgbm_local"]
            ms = hr["models"]["lgbm_spatial"]
            lines.append(
                f"| {lbl} | +{h_str}d | {mp['nse']:.3f} | **{ms['nse']:.3f}** | {ml['nse']:.3f} | "
                f"{ms['kge']:.3f} | {hr['upstream_gain_share_pct']:.1f}% | "
                f"{ms['q95_f1']:.3f} | {100 * ms['coverage_80']:.1f}% |"
            )

    lines += [
        "",
        "## 3. Annual Stability (+3d Horizon, Spatial LightGBM)",
        "",
        "| Basin | Year | Peak Discharge (m³/s) | Persistence NSE | Spatial NSE | KGE | Q95 F1 | CQR Cov80 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b_res in results["basins"].values():
        hr3 = b_res["horizons"].get("3") or next(iter(b_res["horizons"].values()))
        for yr in hr3["yearly"]:
            lines.append(
                f"| {b_res['label']} | {yr['year']} | {yr['max_actual']:,.1f} | "
                f"{yr['persistence_nse']:.3f} | **{yr['spatial_nse']:.3f}** | "
                f"{yr['spatial_kge']:.3f} | {yr['q95_f1']:.3f} | {100 * yr['coverage_80']:.1f}% |"
            )

    return "\n".join(lines) + "\n"


def train_all(
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    horizons: tuple[int, ...] = HORIZONS,
    eval_years: int = 6,
) -> dict[str, Any]:
    q_df, r_df = load_unified_tables(data_dir)
    results: dict[str, Any] = {
        "dataset": {
            "discharge_rows": int(len(q_df)),
            "rain_rows": int(len(r_df)),
            "start": str(q_df["dt"].min().date()),
            "end": str(q_df["dt"].max().date()),
        },
        "basins": {},
    }
    for spec in BASINS:
        if spec.downstream_gauge not in set(q_df["station"].unique()):
            continue
        b_out: dict[str, Any] = {"label": spec.label, "horizons": {}}
        for h in horizons:
            b_out["horizons"][str(h)] = evaluate_basin_horizon(
                q_df,
                r_df,
                spec,
                horizon=h,
                models_dir=Path(models_dir),
                data_dir=Path(data_dir),
                eval_years=eval_years,
            )
        results["basins"][spec.basin_id] = b_out

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), "utf-8"
    )
    (reports_dir / "evaluation.md").write_text(_render_report(results), "utf-8")
    return results
