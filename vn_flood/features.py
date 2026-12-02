"""Spatial-temporal hydrological feature engineering with strict anti-leakage guarantees.

For basin `b`, origin date `t`, and forecast horizon `h` (days):
- Downstream & upstream river discharge features ONLY use observations `<= t`.
- Antecedent rainfall & soil wetness (API, water balance) ONLY use `<= t`.
- Lead-window rainfall (`fc_rain_*`) uses daily precipitation over `(t, t + h]`.
- Target `target_q` is downstream `river_discharge` at `t + h`.

Returns both `all_features` (downstream + upstream spatial routing) and `local_features`
(downstream only) to support a clean spatial ablation study.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .config import BASIN_MAP, DEFAULT_DATA_DIR, BasinSpec

Q_COLS = [
    "station",
    "date",
    "river_discharge",
    "river_discharge_mean",
    "river_discharge_p75",
    "river_discharge_p25",
]
R_COLS = [
    "point",
    "date",
    "precipitation_sum",
    "rain_sum",
    "et0_fao_evapotranspiration",
    "temperature_2m_mean",
]


def _union_sql(data_dir: Path, name: str, key_col: str, cols: list[str]) -> str:
    col_sql = ", ".join(cols)
    sources: list[str] = []
    bf = data_dir / "backfill" / f"{name}.parquet"
    ex = data_dir / "export" / f"{name}.parquet"
    if bf.exists():
        sources.append(f"SELECT {col_sql}, 1 AS _prio FROM read_parquet('{bf.as_posix()}')")
    if ex.exists():
        sources.append(f"SELECT {col_sql}, 2 AS _prio FROM read_parquet('{ex.as_posix()}')")
    if not sources:
        raise FileNotFoundError(
            f"No Parquet for {name!r} in {data_dir}. Run `vnflood backfill` or `crawlkit export`."
        )
    union = " UNION ALL ".join(sources)
    return f"""
        SELECT {col_sql} FROM (
            SELECT *, row_number() OVER (PARTITION BY {key_col}, date ORDER BY _prio DESC) AS _rn
            FROM ({union})
        ) WHERE _rn = 1
    """


def load_unified_tables(data_dir: Path = DEFAULT_DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load deduplicated daily river discharge and basin rainfall tables via DuckDB."""
    data_dir = Path(data_dir)
    con = duckdb.connect()
    q_df = con.execute(_union_sql(data_dir, "river_discharge", "station", Q_COLS)).df()
    r_df = con.execute(_union_sql(data_dir, "basin_rain", "point", R_COLS)).df()
    q_df["dt"] = pd.to_datetime(q_df["date"])
    r_df["dt"] = pd.to_datetime(r_df["date"])
    return q_df, r_df


def _api(rain: pd.Series, decay: float = 0.85) -> pd.Series:
    """Antecedent Precipitation Index (soil-wetness proxy): API_t = decay * API_{t-1} + P_t."""
    vals = rain.fillna(0.0).to_numpy(dtype=float)
    out = np.empty_like(vals)
    acc = 0.0
    for i, v in enumerate(vals):
        acc = decay * acc + v
        out[i] = acc
    return pd.Series(out, index=rain.index)


def _pivot_regular(df: pd.DataFrame, entity_col: str, value_col: str,
                   entities: tuple[str, ...]) -> pd.DataFrame:
    sub = df[df[entity_col].isin(entities)]
    piv = sub.pivot_table(index="dt", columns=entity_col, values=value_col, aggfunc="last")
    if len(piv) == 0:
        return pd.DataFrame()
    full_idx = pd.date_range(piv.index.min(), piv.index.max(), freq="1D")
    return piv.reindex(full_idx)


def build_basin_features(
    q_df: pd.DataFrame,
    r_df: pd.DataFrame,
    basin: str | BasinSpec,
    horizon: int,
    include_target: bool = True,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build point-in-time feature matrix for one basin and horizon `h` (days)."""
    spec = BASIN_MAP[basin] if isinstance(basin, str) else basin

    gauges = (spec.downstream_gauge, *spec.upstream_gauges)
    rpts = (spec.local_rain, *spec.upstream_rain)
    q_piv = _pivot_regular(q_df, "station", "river_discharge", gauges)
    p_piv = _pivot_regular(r_df, "point", "precipitation_sum", rpts)
    et_piv = _pivot_regular(r_df, "point", "et0_fao_evapotranspiration", rpts)
    t_piv = _pivot_regular(r_df, "point", "temperature_2m_mean", (spec.local_rain,))

    common_idx = q_piv.index.intersection(p_piv.index)
    q_piv = q_piv.reindex(common_idx)
    p_piv = p_piv.reindex(common_idx)
    et_piv = et_piv.reindex(common_idx)
    t_piv = t_piv.reindex(common_idx)

    q = q_piv[spec.downstream_gauge]
    loc_p = p_piv[spec.local_rain]
    loc_et = et_piv[spec.local_rain]
    loc_t = t_piv[spec.local_rain]

    out = pd.DataFrame({"basin": spec.basin_id, "dt": common_idx})
    out["target_dt"] = common_idx + pd.Timedelta(days=horizon)
    out = out.set_index("dt")

    # ---------------- LOCAL FEATURES (downstream gauge + local rain) ----------------
    out["q_now"] = q
    out["q_log_now"] = np.log1p(q.clip(lower=0.0))
    for lag in (1, 2, 3, 5, 7, 14, 30):
        out[f"q_lag_{lag}"] = q.shift(lag)
    for win in (3, 7, 14, 30):
        r = q.rolling(win, min_periods=max(2, win // 2))
        out[f"q_roll_mean_{win}"] = r.mean()
        if win in (7, 14):
            out[f"q_roll_max_{win}"] = r.max()
            out[f"q_roll_std_{win}"] = r.std()
    out["q_diff_1"] = q - q.shift(1)
    out["q_diff_2"] = q - q.shift(2)
    out["q_diff_3"] = q - q.shift(3)
    out["q_surge_7d"] = q / (out["q_roll_mean_7"] + 1.0)
    out["q_surge_30d"] = q / (out["q_roll_mean_30"] + 1.0)

    out["loc_rain_now"] = loc_p
    for win in (3, 7, 14):
        out[f"loc_rain_sum_{win}"] = loc_p.rolling(win, min_periods=1).sum()
    out["loc_api_85"] = _api(loc_p, decay=0.85)
    out["loc_water_bal_7"] = (loc_p - loc_et.fillna(0.0)).rolling(7, min_periods=1).sum()
    out["loc_temp_now"] = loc_t
    # Forecasted local rain strictly inside lead window (t, t + h]
    out["loc_fc_rain_sum_h"] = loc_p.rolling(horizon, min_periods=1).sum().shift(-horizon)
    out["loc_fc_rain_max_h"] = loc_p.rolling(horizon, min_periods=1).max().shift(-horizon)

    doy = out["target_dt"].dt.day_of_year
    out["target_doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["target_doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    local_features = [c for c in out.columns if c not in ("basin", "target_dt")]

    # ---------------- UPSTREAM SPATIAL ROUTING FEATURES ----------------
    up_q = q_piv[list(spec.upstream_gauges)].sum(axis=1, min_count=1)
    out["up_q_now"] = up_q
    out["up_q_log_now"] = np.log1p(up_q.clip(lower=0.0))
    for lag in (1, 2, 3, 5):
        out[f"up_q_lag_{lag}"] = up_q.shift(lag)
    out["up_q_diff_1"] = up_q - up_q.shift(1)
    out["up_q_diff_2"] = up_q - up_q.shift(2)
    out["up_q_diff_3"] = up_q - up_q.shift(3)
    out["up_q_max_3d"] = up_q.rolling(3, min_periods=1).max()
    out["up_q_ratio_down"] = up_q / (q + 1.0)
    out["up_q_excess"] = up_q - q

    up_p_mean = p_piv[list(spec.upstream_rain)].mean(axis=1)
    up_p_max = p_piv[list(spec.upstream_rain)].max(axis=1)
    up_et_mean = et_piv[list(spec.upstream_rain)].mean(axis=1)
    out["up_rain_mean_now"] = up_p_mean
    out["up_rain_max_now"] = up_p_max
    for win in (3, 7, 14):
        out[f"up_rain_sum_{win}"] = up_p_mean.rolling(win, min_periods=1).sum()
        out[f"up_rain_max_sum_{win}"] = up_p_max.rolling(win, min_periods=1).sum()
    out["up_api_85"] = _api(up_p_mean, decay=0.85)
    out["up_api_92"] = _api(up_p_mean, decay=0.92)
    out["up_water_bal_7"] = (up_p_mean - up_et_mean.fillna(0.0)).rolling(7, min_periods=1).sum()
    # Lead-window upstream forecasted rain (captures hydraulic routing delay!)
    out["up_fc_rain_sum_h"] = up_p_mean.rolling(horizon, min_periods=1).sum().shift(-horizon)
    out["up_fc_rain_max_h"] = up_p_max.rolling(horizon, min_periods=1).max().shift(-horizon)
    half_h = max(1, (horizon + 1) // 2)
    out["up_fc_rain_early"] = up_p_mean.rolling(half_h, min_periods=1).sum().shift(-half_h)

    all_features = [c for c in out.columns if c not in ("basin", "target_dt")]

    # Metadata & target
    out["baseline_persistence"] = q
    if include_target:
        out["target_q"] = q.shift(-horizon)

    out = out.reset_index()
    req = ["q_now", "q_lag_14", "up_q_now", "up_fc_rain_sum_h"]
    if include_target:
        req.append("target_q")
    out = out.dropna(subset=req).sort_values("dt").reset_index(drop=True)
    return out, all_features, local_features
