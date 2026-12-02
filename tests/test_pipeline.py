"""Unit tests: zero discharge leakage, purge gap, hydrology metrics, CQR, and synthetic E2E."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from vn_flood.config import BASINS
from vn_flood.features import build_basin_features
from vn_flood.metrics import evaluate_hydro
from vn_flood.predict import predict_latest
from vn_flood.splits import annual_walk_forward_splits
from vn_flood.train import _cqr_margin, train_all


def _synthetic_tables(days: int = 420) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=days, freq="1D")
    t = np.arange(days)
    season = 1.0 + 0.8 * np.sin(2 * np.pi * (t - 150) / 365.25)

    q_rows, r_rows = [], []
    for spec in BASINS:
        up_rain = np.clip(rng.exponential(10.0 * season), 0.0, 150.0)
        up_q = np.clip(500.0 * season + np.convolve(up_rain, [15, 25, 10], mode="same"), 50, 40000)
        # Downstream reflects upstream wave with a 2-day routing lag
        down_q = np.roll(up_q, 2) * 1.15 + rng.normal(0, 40.0, days)
        down_q[:2] = up_q[:2] * 1.15
        down_q = np.clip(down_q, 50.0, None)

        for st, vals in [(spec.downstream_gauge, down_q), *[(g, up_q / len(spec.upstream_gauges)) for g in spec.upstream_gauges]]:
            q_rows.append(pd.DataFrame({
                "station": st,
                "date": dates.strftime("%Y-%m-%d"),
                "dt": dates,
                "river_discharge": vals,
                "river_discharge_mean": vals * 1.02,
                "river_discharge_p75": vals * 1.15,
                "river_discharge_p25": vals * 0.88,
            }))
        for pt in (spec.local_rain, *spec.upstream_rain):
            r_rows.append(pd.DataFrame({
                "point": pt,
                "date": dates.strftime("%Y-%m-%d"),
                "dt": dates,
                "precipitation_sum": up_rain + rng.uniform(0, 3, days),
                "rain_sum": up_rain,
                "et0_fao_evapotranspiration": np.full(days, 3.8),
                "temperature_2m_mean": 25.0 + 4.0 * np.sin(2 * np.pi * t / 365.25),
            }))
    return pd.concat(q_rows, ignore_index=True), pd.concat(r_rows, ignore_index=True)


def test_no_discharge_future_leakage():
    """Perturbing downstream & upstream discharge AFTER t0 MUST NOT change any feature at dt <= t0."""
    q_df, r_df = _synthetic_tables(days=120)
    q_pert = q_df.copy()
    cutoff = pd.Timestamp("2024-03-15")
    q_pert.loc[q_pert["dt"] > cutoff, "river_discharge"] += 50000.0

    f1, all_cols, _ = build_basin_features(q_df, r_df, "mekong", horizon=5)
    f2, _, _ = build_basin_features(q_pert, r_df, "mekong", horizon=5)

    pre1 = f1[f1["dt"] <= cutoff][all_cols].reset_index(drop=True)
    pre2 = f2[f2["dt"] <= cutoff][all_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(pre1, pre2)


def test_walk_forward_purge_gap():
    q_df, r_df = _synthetic_tables(days=420)
    df, _, _ = build_basin_features(q_df, r_df, "red_river", horizon=5)
    folds = annual_walk_forward_splits(df, horizon=5, eval_years=3)
    assert len(folds) >= 2
    for f in folds:
        assert f.train_end + pd.Timedelta(days=5) <= f.val_start
        assert len(set(f.train_idx) & set(f.val_idx)) == 0
        assert len(set(f.fit_idx) & set(f.cal_idx)) == 0


def test_hydro_metrics_and_cqr():
    y = np.array([100.0, 200.0, 300.0, 800.0, 1200.0, 2000.0])
    p = np.array([110.0, 190.0, 310.0, 780.0, 1180.0, 1950.0])
    m = evaluate_hydro(y, p, q90_thr=1000.0, q95_thr=1500.0, y_low=p - 100, y_high=p + 100)
    assert m["nse"] > 0.99 and m["kge"] > 0.95 and m["q95_f1"] == 1.0 and m["coverage_80"] == 1.0

    rng = np.random.default_rng(1)
    y_cal = rng.normal(5.0, 1.0, 2000)
    # Deliberately narrow raw quantiles -> CQR margin must be positive and push coverage near 80%
    margin = _cqr_margin(y_cal, np.full(2000, 4.8), np.full(2000, 5.2), alpha=0.20)
    y_te = rng.normal(5.0, 1.0, 2000)
    cov = np.mean((y_te >= 4.8 - margin) & (y_te <= 5.2 + margin))
    assert margin > 0.8 and 0.76 <= cov <= 0.84


def test_end_to_end_synthetic_pipeline(tmp_path):
    q_df, r_df = _synthetic_tables(days=420)
    bf = tmp_path / "data" / "backfill"
    bf.mkdir(parents=True)
    con = duckdb.connect()
    con.register("_q", q_df.drop(columns=["dt"]))
    con.register("_r", r_df.drop(columns=["dt"]))
    con.execute(f"COPY _q TO '{(bf / 'river_discharge.parquet').as_posix()}' (FORMAT parquet)")
    con.execute(f"COPY _r TO '{(bf / 'basin_rain.parquet').as_posix()}' (FORMAT parquet)")

    res = train_all(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        horizons=(1, 3),
        eval_years=2,
    )
    assert "mekong" in res["basins"]
    assert (tmp_path / "reports" / "evaluation.md").exists()
    preds = predict_latest(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        horizons=(1, 3),
        alert=False,
    )
    assert len(preds) == 6  # 3 basins * 2 horizons
