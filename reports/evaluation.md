# Hydrological Evaluation Report — Vietnam River Flood Forecasting

Validation: **Annual Purged Expanding-Window Walk-Forward CV** (6 full flood years `2021–2026`, `horizon`-day purge gap, training-fold-only Q90/Q95 thresholds).

## 1. Model & Spatial Ablation Summary (+3d & +5d Lead Times)

| Basin | Horizon | Model | NSE | KGE | RelMAE | Flood F1 (≥Q95) | CSI (≥Q95) | Raw Cov80 | **CQR Cov80** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Red River (Hà Nội) | +3d | persistence | 0.809 | 0.904 | 24.2% | 0.621 | 0.451 | — | — |
| Red River (Hà Nội) | +3d | ridge | 0.859 | 0.907 | 16.0% | 0.693 | 0.530 | — | — |
| Red River (Hà Nội) | +3d | lgbm_raw | 0.920 | 0.876 | 14.1% | 0.763 | 0.616 | — | — |
| Red River (Hà Nội) | +3d | lgbm_local | 0.860 | 0.871 | 18.6% | 0.662 | 0.494 | — | — |
| Red River (Hà Nội) | +3d | **lgbm_spatial** | **0.913** | 0.861 | 13.8% | 0.803 | 0.671 | 57.4% | **77.7%** |
| Red River (Hà Nội) | +5d | persistence | 0.658 | 0.829 | 33.7% | 0.464 | 0.302 | — | — |
| Red River (Hà Nội) | +5d | ridge | 0.704 | 0.796 | 21.5% | 0.686 | 0.522 | — | — |
| Red River (Hà Nội) | +5d | lgbm_raw | 0.870 | 0.829 | 19.7% | 0.601 | 0.429 | — | — |
| Red River (Hà Nội) | +5d | lgbm_local | 0.784 | 0.814 | 25.6% | 0.445 | 0.286 | — | — |
| Red River (Hà Nội) | +5d | **lgbm_spatial** | **0.860** | 0.809 | 19.3% | 0.587 | 0.416 | 54.7% | **78.2%** |
| Cả River (Nghệ An) | +3d | persistence | 0.632 | 0.816 | 39.7% | 0.595 | 0.423 | — | — |
| Cả River (Nghệ An) | +3d | ridge | 0.702 | 0.822 | 27.0% | 0.697 | 0.535 | — | — |
| Cả River (Nghệ An) | +3d | lgbm_raw | 0.860 | 0.820 | 22.1% | 0.788 | 0.651 | — | — |
| Cả River (Nghệ An) | +3d | lgbm_local | 0.804 | 0.753 | 24.4% | 0.759 | 0.612 | — | — |
| Cả River (Nghệ An) | +3d | **lgbm_spatial** | **0.858** | 0.806 | 21.1% | 0.792 | 0.656 | 55.6% | **77.6%** |
| Cả River (Nghệ An) | +5d | persistence | 0.358 | 0.679 | 54.9% | 0.441 | 0.283 | — | — |
| Cả River (Nghệ An) | +5d | ridge | 0.256 | 0.501 | 34.2% | 0.711 | 0.552 | — | — |
| Cả River (Nghệ An) | +5d | lgbm_raw | 0.846 | 0.823 | 25.8% | 0.743 | 0.591 | — | — |
| Cả River (Nghệ An) | +5d | lgbm_local | 0.732 | 0.692 | 31.8% | 0.645 | 0.476 | — | — |
| Cả River (Nghệ An) | +5d | **lgbm_spatial** | **0.847** | 0.811 | 24.8% | 0.728 | 0.573 | 51.6% | **79.7%** |
| Mekong River (Tân Châu) | +3d | persistence | 0.931 | 0.965 | 14.4% | 0.605 | 0.434 | — | — |
| Mekong River (Tân Châu) | +3d | ridge | 0.962 | 0.978 | 9.9% | 0.564 | 0.393 | — | — |
| Mekong River (Tân Châu) | +3d | lgbm_raw | 0.966 | 0.979 | 9.2% | 0.715 | 0.556 | — | — |
| Mekong River (Tân Châu) | +3d | lgbm_local | 0.948 | 0.951 | 11.6% | 0.517 | 0.349 | — | — |
| Mekong River (Tân Châu) | +3d | **lgbm_spatial** | **0.968** | 0.983 | 8.8% | 0.733 | 0.579 | 66.5% | **79.8%** |
| Mekong River (Tân Châu) | +5d | persistence | 0.883 | 0.942 | 20.4% | 0.474 | 0.310 | — | — |
| Mekong River (Tân Châu) | +5d | ridge | 0.925 | 0.962 | 15.2% | 0.427 | 0.272 | — | — |
| Mekong River (Tân Châu) | +5d | lgbm_raw | 0.952 | 0.973 | 12.4% | 0.613 | 0.442 | — | — |
| Mekong River (Tân Châu) | +5d | lgbm_local | 0.907 | 0.922 | 16.8% | 0.277 | 0.161 | — | — |
| Mekong River (Tân Châu) | +5d | **lgbm_spatial** | **0.953** | 0.975 | 12.0% | 0.604 | 0.432 | 66.7% | **81.4%** |

## 2. Full Horizon Progression — Spatial LightGBM vs Persistence

| Basin | Horizon | Persistence NSE | **Spatial NSE** | Local-only NSE | Spatial KGE | Upstream Gain Share | Q95 Flood F1 | CQR Cov80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Red River (Hà Nội) | +1d | 0.969 | **0.974** | 0.965 | 0.937 | 15.4% | 0.890 | 78.2% |
| Red River (Hà Nội) | +3d | 0.809 | **0.913** | 0.860 | 0.861 | 82.7% | 0.803 | 77.7% |
| Red River (Hà Nội) | +5d | 0.658 | **0.860** | 0.784 | 0.809 | 63.5% | 0.587 | 78.2% |
| Red River (Hà Nội) | +7d | 0.544 | **0.828** | 0.738 | 0.781 | 51.8% | 0.447 | 77.5% |
| Cả River (Nghệ An) | +1d | 0.929 | **0.945** | 0.940 | 0.899 | 4.0% | 0.902 | 78.6% |
| Cả River (Nghệ An) | +3d | 0.632 | **0.858** | 0.804 | 0.806 | 30.0% | 0.792 | 77.6% |
| Cả River (Nghệ An) | +5d | 0.358 | **0.847** | 0.732 | 0.811 | 60.1% | 0.728 | 79.7% |
| Cả River (Nghệ An) | +7d | 0.121 | **0.822** | 0.701 | 0.775 | 69.0% | 0.734 | 78.2% |
| Mekong River (Tân Châu) | +1d | 0.987 | **0.996** | 0.992 | 0.997 | 22.6% | 0.902 | 79.9% |
| Mekong River (Tân Châu) | +3d | 0.931 | **0.968** | 0.948 | 0.983 | 87.4% | 0.733 | 79.8% |
| Mekong River (Tân Châu) | +5d | 0.883 | **0.953** | 0.907 | 0.975 | 96.6% | 0.604 | 81.4% |
| Mekong River (Tân Châu) | +7d | 0.845 | **0.940** | 0.875 | 0.969 | 96.3% | 0.535 | 82.3% |

## 3. Annual Stability (+3d Horizon, Spatial LightGBM)

| Basin | Year | Peak Discharge (m³/s) | Persistence NSE | Spatial NSE | KGE | Q95 F1 | CQR Cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Red River (Hà Nội) | 2021 | 11,613.5 | 0.765 | **0.909** | 0.947 | 0.000 | 77.5% |
| Red River (Hà Nội) | 2022 | 15,884.5 | 0.765 | **0.914** | 0.951 | 0.757 | 81.6% |
| Red River (Hà Nội) | 2023 | 14,486.7 | 0.854 | **0.937** | 0.888 | 0.696 | 73.4% |
| Red River (Hà Nội) | 2024 | 29,511.1 | 0.719 | **0.850** | 0.748 | 0.750 | 79.5% |
| Red River (Hà Nội) | 2025 | 19,141.6 | 0.852 | **0.930** | 0.827 | 0.860 | 64.9% |
| Red River (Hà Nội) | 2026 | 13,994.9 | 0.888 | **0.964** | 0.937 | 0.588 | 90.1% |
| Cả River (Nghệ An) | 2021 | 5,519.8 | 0.608 | **0.937** | 0.931 | 0.857 | 84.4% |
| Cả River (Nghệ An) | 2022 | 4,548.9 | 0.751 | **0.894** | 0.927 | 0.720 | 68.0% |
| Cả River (Nghệ An) | 2023 | 4,035.4 | 0.723 | **0.903** | 0.933 | 0.857 | 72.0% |
| Cả River (Nghệ An) | 2024 | 9,267.3 | 0.685 | **0.827** | 0.698 | 0.600 | 75.4% |
| Cả River (Nghệ An) | 2025 | 10,231.9 | 0.504 | **0.803** | 0.645 | 0.889 | 78.9% |
| Cả River (Nghệ An) | 2026 | 4,354.1 | 0.771 | **0.941** | 0.968 | 0.765 | 87.4% |
| Mekong River (Tân Châu) | 2021 | 58,883.4 | 0.885 | **0.974** | 0.968 | 0.696 | 86.9% |
| Mekong River (Tân Châu) | 2022 | 83,559.3 | 0.868 | **0.940** | 0.951 | 0.583 | 82.7% |
| Mekong River (Tân Châu) | 2023 | 44,873.5 | 0.969 | **0.950** | 0.923 | 0.125 | 72.3% |
| Mekong River (Tân Châu) | 2024 | 59,702.5 | 0.953 | **0.982** | 0.986 | 0.857 | 85.8% |
| Mekong River (Tân Châu) | 2025 | 52,600.8 | 0.932 | **0.974** | 0.986 | 0.840 | 84.4% |
| Mekong River (Tân Châu) | 2026 | 57,278.6 | 0.964 | **0.984** | 0.958 | 0.861 | 65.5% |
