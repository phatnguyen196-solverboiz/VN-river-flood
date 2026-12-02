"""Annual purged expanding-window walk-forward splits with conformal calibration slice."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class HydroFold:
    fold_id: int
    val_year: int
    fit_idx: pd.Index      # model training slice
    cal_idx: pd.Index      # chronological conformal calibration slice (before purge gap)
    train_idx: pd.Index    # fit_idx + cal_idx (for point models & threshold calculation)
    val_idx: pd.Index
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp


def annual_walk_forward_splits(
    df: pd.DataFrame,
    horizon: int,
    eval_years: int = 6,
    cal_days: int = 365,
) -> list[HydroFold]:
    """Chronological expanding-window splits evaluating full calendar years with purge gap."""
    dt = pd.to_datetime(df["dt"])
    years = sorted(dt.dt.year.unique())
    purge = pd.Timedelta(days=horizon)

    if len(years) >= eval_years + 3:
        target_years = years[-eval_years:]
        folds: list[HydroFold] = []
        for yr in target_years:
            val_start = pd.Timestamp(year=yr, month=1, day=1)
            val_end = pd.Timestamp(year=yr, month=12, day=31)
            train_cutoff = val_start - purge
            train_idx = df.index[dt <= train_cutoff]
            val_idx = df.index[(dt >= val_start) & (dt <= val_end)]
            if len(train_idx) < 365 or len(val_idx) < 60:
                continue
            cal_start = train_cutoff - pd.Timedelta(days=cal_days)
            fit_idx = df.index[dt <= cal_start - purge]
            cal_idx = df.index[(dt > cal_start) & (dt <= train_cutoff)]
            assert dt.loc[train_idx].max() + purge <= dt.loc[val_idx].min(), "Purge gap violated!"
            folds.append(
                HydroFold(
                    fold_id=len(folds) + 1,
                    val_year=int(yr),
                    fit_idx=fit_idx,
                    cal_idx=cal_idx,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    train_end=dt.loc[train_idx].max(),
                    val_start=dt.loc[val_idx].min(),
                    val_end=dt.loc[val_idx].max(),
                )
            )
        if folds:
            return folds

    # Fallback for shorter synthetic test datasets
    t_min, t_max = dt.min(), dt.max()
    total_days = (t_max - t_min).days
    n_folds = 3
    val_span = max(15, int(total_days * 0.15))
    first_val = t_max - pd.Timedelta(days=val_span * n_folds)
    folds = []
    for i in range(n_folds):
        vs = first_val + pd.Timedelta(days=val_span * i)
        ve = t_max if i == n_folds - 1 else vs + pd.Timedelta(days=val_span - 1)
        tc = vs - purge
        train_idx = df.index[dt <= tc]
        val_idx = df.index[(dt >= vs) & (dt <= ve)]
        if len(train_idx) < 30 or len(val_idx) < 10:
            continue
        cal_cut = tc - pd.Timedelta(days=max(15, int((tc - t_min).days * 0.2)))
        fit_idx = df.index[dt <= cal_cut - purge]
        cal_idx = df.index[(dt > cal_cut) & (dt <= tc)]
        assert dt.loc[train_idx].max() + purge <= dt.loc[val_idx].min()
        folds.append(
            HydroFold(
                fold_id=len(folds) + 1,
                val_year=int(vs.year),
                fit_idx=fit_idx,
                cal_idx=cal_idx,
                train_idx=train_idx,
                val_idx=val_idx,
                train_end=dt.loc[train_idx].max(),
                val_start=dt.loc[val_idx].min(),
                val_end=dt.loc[val_idx].max(),
            )
        )
    if not folds:
        raise ValueError("Not enough date range to construct walk-forward folds.")
    return folds
