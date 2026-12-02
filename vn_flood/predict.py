"""Live +1d/+3d/+5d/+7d river flood inference & optional Telegram alerting."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from crawlkit.core.notify import notify

from .config import BASINS, DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, DEFAULT_REPORTS_DIR, HORIZONS
from .features import build_basin_features, load_unified_tables


def _flood_level(q: float, q90: float, q95: float) -> str:
    if q >= q95:
        return "MAJOR_FLOOD (>=Q95)"
    if q >= q90:
        return "HIGH_WATER (>=Q90)"
    return "NORMAL"


def predict_latest(
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    horizons: tuple[int, ...] = HORIZONS,
    alert: bool = False,
) -> list[dict[str, Any]]:
    q_df, r_df = load_unified_tables(data_dir)
    today = pd.Timestamp(date.today())
    glofas_lookup = q_df.set_index(["station", "dt"])["river_discharge_mean"].to_dict()

    forecasts: list[dict[str, Any]] = []
    for spec in BASINS:
        for h in horizons:
            mp = Path(models_dir) / f"{spec.basin_id}_h{h}.joblib"
            if not mp.exists():
                continue
            bundle = joblib.load(mp)
            feat_df, _, _ = build_basin_features(q_df, r_df, spec, horizon=h, include_target=False)
            if len(feat_df) == 0:
                continue
            eligible = feat_df[feat_df["dt"] <= today]
            row = eligible.iloc[-1] if len(eligible) else feat_df.iloc[-1]
            x = pd.DataFrame([row[bundle["feature_cols"]].to_dict()])

            pred_z = float(bundle["point"].predict(x)[0])
            lo_z = float(bundle["p10"].predict(x)[0])
            hi_z = max(float(bundle["p90"].predict(x)[0]), lo_z)
            m_z = float(bundle["cqr_margin_z"])

            pred = float(np.expm1(np.clip(pred_z, 0.0, 12.0)))
            cqr_lo = float(np.expm1(np.clip(lo_z - m_z, 0.0, 12.0)))
            cqr_hi = float(np.expm1(np.clip(hi_z + m_z, 0.0, 12.0)))
            glofas = glofas_lookup.get((spec.downstream_gauge, row["target_dt"]))

            forecasts.append({
                "basin": spec.basin_id,
                "label": spec.label,
                "origin_date": str(row["dt"].date()),
                "horizon_d": h,
                "target_date": str(row["target_dt"].date()),
                "current_q": round(float(row["q_now"]), 1),
                "pred_q": round(pred, 1),
                "cqr_p10": round(cqr_lo, 1),
                "cqr_p90": round(cqr_hi, 1),
                "glofas_mean": round(float(glofas), 1) if pd.notna(glofas) else None,
                "q95_thr": round(float(bundle["q95_thr"]), 1),
                "alert_level": _flood_level(pred, bundle["q90_thr"], bundle["q95_thr"]),
            })

    out = Path(reports_dir) / "latest_forecast.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(forecasts, indent=2, ensure_ascii=False), "utf-8")

    if alert:
        major = [f for f in forecasts if f["alert_level"].startswith("MAJOR_FLOOD")]
        if major:
            lines = ["⚠️ Vietnam River Flood Alert (≥ Basin Q95):"]
            for f in major:
                lines.append(
                    f"- {f['label']} (+{f['horizon_d']}d, {f['target_date']}): "
                    f"{f['pred_q']:,.0f} m³/s (CQR: {f['cqr_p10']:,.0f}–{f['cqr_p90']:,.0f})"
                )
            notify("\n".join(lines))

    return forecasts
