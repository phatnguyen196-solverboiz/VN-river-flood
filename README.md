# VN-river-flood

A spatiotemporal river-discharge forecasting system (`+1d / +3d / +5d / +7d`) with **Split Conformalized Quantile Regression (CQR)** for uncertainty calibration and early warning for extreme flood peaks (`≥ Q90 / Q95`). It covers three key river basins in Vietnam: the **Red River (Hà Nội)**, the **Cả River (Nghệ An)**, and the **Mekong River (Tân Châu)**.

The data collection layer uses **[crawlkit](https://github.com/phatnguyen196-solverboiz/crawlkit)** to connect to Open-Meteo GloFAS (`flood-api`) and basin weather data (`archive-api` / `forecast-api`). All gauge coordinates are snapped directly to the main river channel's grid cells (0.05°).

```mermaid
flowchart LR
  subgraph Data["Data Layer (crawlkit + DuckDB)"]
    BF["12-Year Backfill (2015–2026)<br/>7 river gauges · 10 rain points"] --> U["DuckDB Unified Tables<br/>dedup by (station, date)"]
    CR["Daily crawlkit run<br/>14d past + 10d forecast"] --> U
  end
  subgraph ML["Hydrological ML Layer (vn_flood)"]
    U --> F["Spatial-Temporal Features (59)<br/>33 local + 26 upstream routing/API"]
    F --> CV["Annual Purged Walk-Forward CV<br/>6 flood years (2021–2026)"]
    CV --> M["Per-Basin LightGBM (log1p)<br/>vs Persistence · Ridge · Raw · Local"]
    CV --> CQR["Split CQR Calibration<br/>calibrated P10–P90 bands"]
    M --> P["Live Forecast + Q95 Flood Alert"]
  end
```

---

## Hydrological stations and basin network

| Basin | Downstream gauge (target) | Upstream discharge gauges | Upstream rainfall and evapotranspiration (ET₀) sites |
|---|---|---|---|
| **Red River** | Hà Nội (`21.00, 105.80`) | Yên Bái (`21.65, 104.88`), Hòa Bình (`20.87, 105.28`) | Lào Cai, Sơn La, Hà Giang |
| **Cả (Lam) River** | Vinh (`18.62, 105.68`) | Con Cuông (`18.99, 104.93`) | Tương Dương, Xiangkhouang (Laos) |
| **Mekong River** | Tân Châu (`10.75, 105.29`) | Kratie (`12.43, 105.97`, Cambodia) | Stung Treng, Pakse |

---

## Results from six years of walk-forward CV (`2021–2026`)

All flood alert thresholds (`Q90`, `Q95`) and CQR interval adjustments are derived solely from the training and calibration sets before the `horizon`-day purge gap. See [reports/evaluation.md](reports/evaluation.md) for the full results.

### 1. Performance by forecast horizon and contribution of upstream signals

| Basin | Horizon | Persistence NSE | Local-only NSE | **Spatial NSE** | Spatial KGE | Upstream share of gain | Q95 Flood F1 | Raw Cov80 → **CQR Cov80** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Red River (Hà Nội)** | +1d | 0.969 | 0.965 | **0.974** | 0.937 | 15.4% | 0.890 | 68.0% → **78.2%** |
| **Red River (Hà Nội)** | +3d | 0.809 | 0.860 | **0.913** | 0.861 | 82.7% | 0.803 | 57.4% → **77.7%** |
| **Red River (Hà Nội)** | +5d | 0.658 | 0.784 | **0.860** | 0.809 | 63.5% | 0.587 | 54.7% → **78.2%** |
| **Red River (Hà Nội)** | +7d | 0.544 | 0.738 | **0.828** | 0.781 | 51.8% | 0.447 | 51.6% → **77.5%** |
| **Cả River (Nghệ An)** | +1d | 0.929 | 0.940 | **0.945** | 0.899 | 4.0% | 0.902 | 63.8% → **78.6%** |
| **Cả River (Nghệ An)** | +3d | 0.632 | 0.804 | **0.858** | 0.806 | 30.0% | 0.792 | 55.6% → **77.6%** |
| **Cả River (Nghệ An)** | +5d | 0.358 | 0.732 | **0.847** | 0.811 | 60.1% | 0.728 | 51.6% → **79.7%** |
| **Cả River (Nghệ An)** | +7d | 0.121 | 0.701 | **0.822** | 0.775 | 69.0% | 0.734 | 51.1% → **78.2%** |
| **Mekong River (Tân Châu)** | +1d | 0.987 | 0.992 | **0.996** | 0.997 | 22.6% | 0.902 | 67.9% → **79.9%** |
| **Mekong River (Tân Châu)** | +3d | 0.931 | 0.948 | **0.968** | 0.983 | 87.4% | 0.733 | 66.5% → **79.8%** |
| **Mekong River (Tân Châu)** | +5d | 0.883 | 0.907 | **0.953** | 0.975 | 96.6% | 0.604 | 66.7% → **81.4%** |
| **Mekong River (Tân Châu)** | +7d | 0.845 | 0.875 | **0.940** | 0.969 | 96.3% | 0.535 | 64.6% → **82.3%** |

Upstream signals are particularly important for flood alerts at longer horizons. For the **Mekong River (+5d)**, removing the Kratie gauge and upstream rainfall drops `Q95 Flood F1` from **0.604** to **0.277**. For the **Cả River (+7d)**, persistence falls to an NSE of `0.121`, while the spatial model retains **`0.822`**.

![NSE comparison for persistence, local-only LightGBM, and spatial LightGBM](reports/figures/horizon_nse_ablation.png)

### 2. Historical validation: Typhoon Yagi flood (September 2024, Red River)

The September 2024 flood peaked at **29,511 m³/s** in Hà Nội, roughly twice the typical annual peak of `11,000–15,000 m³/s`. On the 2024 holdout at the **+3-day** horizon, persistence dropped to an NSE of `0.719`, while spatial LightGBM reached **`0.850`** (`Q95 F1 = 0.750`, CQR coverage `79.5%`).

![Red River flooding during Typhoon Yagi in September 2024](reports/figures/yagi_2024_red_river.png)

### 3. Mekong flow routing (Kratie → Tân Châu, +5 days)

![Mekong flow routing during the 2024 flood season](reports/figures/mekong_2024_routing.png)

### 4. Uncertainty calibration with Split CQR and the most important features

Uncalibrated quantile regression falls well below the `80%` coverage target as the forecast horizon increases (`51.1%–68.0%`). Applying **Split CQR** in `log1p` space to the latest 365 calibration days before each test year brings empirical coverage to **`77.5%–82.3%`** across all 12 basin–horizon combinations.

![CQR calibration and the most important features](reports/figures/cqr_calibration_and_drivers.png)

---

## Error analysis and current limitations

1. **Trade-off between `log1p` and the raw target at unprecedented peaks:** The `log1p` transform consistently improves `RelMAE` and `Q95 Flood F1` at `+3d` (for example, `0.803` vs. `0.763` for Red River `Q95 Flood F1`). However, the tree model has limited ability to extrapolate around peaks outside the historical range, such as Typhoon Yagi in 2024 (`29,511 m³/s`, `KGE = 0.748` versus `0.951` in 2022). Options include combining it with a linear or physical model through residual modeling or weighting extremes more heavily.
2. **Lower `Q95 F1` in years with few floods or at `+7d`:** When the test year has almost no peaks above the historical `Q95` threshold (for example, the Red River peaked at `11,614 m³/s` in 2021 and the Mekong at `44,874 m³/s` in 2023), a few days of small errors near the hard threshold can have a large effect on F1.
3. **No explicit modeling of hydroelectric reservoir releases:** GloFAS reflects the natural water balance but does not provide actual release gate schedules for upstream reservoirs (Sơn La, Hòa Bình, Bản Vẽ, and the upper Mekong).
4. **Perfect-prog assumption for rainfall in the forecast window `(t, t + h]`:** The 2015–2026 backtest uses ERA5 reanalysis rainfall during the routing window, whereas live operation uses numerical weather prediction (NWP) forecasts. Large rainfall forecast errors contribute to flood-peak error at `+5d / +7d`.

---

## Repository layout

```text
VN-river-flood/
├── crawlkit.yaml                   # crawlkit project configuration
├── adapters/
│   ├── river_discharge.py          # GloFAS adapter for 7 downstream and upstream gauges
│   └── basin_rain.py               # Rainfall and ET0 adapter for 10 sites across 3 basins
├── vn_flood/
│   ├── config.py                   # Basin catalog and GloFAS river-channel grid coordinates
│   ├── backfill.py                 # 12-year backfill (2015–2026) using the adapter parsers
│   ├── features.py                 # 59 spatiotemporal features (33 local + 26 upstream)
│   ├── splits.py                   # Annual purged walk-forward CV + calibration slice
│   ├── metrics.py                  # NSE, KGE, RelMAE, Q90/Q95 Flood F1 & CSI, Coverage
│   ├── train.py                    # Per-basin training, spatial ablation, and Split CQR
│   ├── plots.py                    # Generates 4 hydrological and uncertainty calibration figures
│   ├── predict.py                  # Live +1d..+7d forecasts against GloFAS and Telegram alerts
│   └── cli.py                      # CLI `vnflood`
├── reports/                        # evaluation.md, metrics.json, latest_forecast.json, figures/
├── tests/test_pipeline.py          # Leakage, purge-gap, CQR, and synthetic end-to-end tests
└── .github/workflows/              # CI (ruff + pytest) and daily data collection
```
