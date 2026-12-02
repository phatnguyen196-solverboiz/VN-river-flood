# VN-river-flood

Hệ thống dự báo lưu lượng dòng chảy theo không gian–thời gian (`+1d / +3d / +5d / +7d`), hiệu chỉnh bất định bằng **Split Conformalized Quantile Regression (CQR)** và cảnh báo sớm đỉnh lũ cực trị (`≥ Q90 / Q95`) cho 3 lưu vực sông trọng điểm tại Việt Nam: **Sông Hồng (Hà Nội)**, **Sông Cả (Nghệ An)** và **Sông Mê Kông (Tân Châu)**.

Tầng thu thập dữ liệu sử dụng **[crawlkit](https://github.com/phatnguyen196-solverboiz/crawlkit)** kết nối Open-Meteo GloFAS (`flood-api`) và khí tượng lưu vực (`archive-api` / `forecast-api`), với toàn bộ tọa độ trạm được căn khớp trực tiếp vào ô lưới lòng sông chính (0.05°).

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

## Mạng lưới trạm thủy văn & lưu vực

| Lưu vực | Trạm hạ lưu (mục tiêu) | Trạm dòng chảy thượng nguồn | Điểm mưa & bốc thoát hơi nước (ET₀) thượng nguồn |
|---|---|---|---|
| **Sông Hồng** | Hà Nội (`21.00, 105.80`) | Yên Bái (`21.65, 104.88`), Hòa Bình (`20.87, 105.28`) | Lào Cai, Sơn La, Hà Giang |
| **Sông Cả (Lam)** | Vinh (`18.62, 105.68`) | Con Cuông (`18.99, 104.93`) | Tương Dương, Xiangkhouang (Lào) |
| **Sông Mê Kông** | Tân Châu (`10.75, 105.29`) | Kratie (`12.43, 105.97`, Campuchia) | Stung Treng, Pakse |

---

## Kết quả thực nghiệm (6 năm Walk-Forward CV, `2021–2026`)

Mọi ngưỡng cảnh báo lũ (`Q90`, `Q95`) và biên hiệu chỉnh CQR được tính hoàn toàn trên tập huấn luyện/hiệu chỉnh trước mốc purge gap (`horizon` ngày). Chi tiết đầy đủ xem tại [reports/evaluation.md](reports/evaluation.md).

### 1. Hiệu năng theo chân trời & đóng góp của tín hiệu thượng nguồn

| Lưu vực | Chân trời | Persistence NSE | Local-only NSE | **Spatial NSE** | Spatial KGE | Tỷ trọng Gain thượng nguồn | Q95 Flood F1 | Raw Cov80 → **CQR Cov80** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Sông Hồng (Hà Nội)** | +1d | 0.969 | 0.965 | **0.974** | 0.937 | 15.4% | 0.890 | 68.0% → **78.2%** |
| **Sông Hồng (Hà Nội)** | +3d | 0.809 | 0.860 | **0.913** | 0.861 | 82.7% | 0.803 | 57.4% → **77.7%** |
| **Sông Hồng (Hà Nội)** | +5d | 0.658 | 0.784 | **0.860** | 0.809 | 63.5% | 0.587 | 54.7% → **78.2%** |
| **Sông Hồng (Hà Nội)** | +7d | 0.544 | 0.738 | **0.828** | 0.781 | 51.8% | 0.447 | 51.6% → **77.5%** |
| **Sông Cả (Nghệ An)** | +1d | 0.929 | 0.940 | **0.945** | 0.899 | 4.0% | 0.902 | 63.8% → **78.6%** |
| **Sông Cả (Nghệ An)** | +3d | 0.632 | 0.804 | **0.858** | 0.806 | 30.0% | 0.792 | 55.6% → **77.6%** |
| **Sông Cả (Nghệ An)** | +5d | 0.358 | 0.732 | **0.847** | 0.811 | 60.1% | 0.728 | 51.6% → **79.7%** |
| **Sông Cả (Nghệ An)** | +7d | 0.121 | 0.701 | **0.822** | 0.775 | 69.0% | 0.734 | 51.1% → **78.2%** |
| **Sông Mê Kông (Tân Châu)** | +1d | 0.987 | 0.992 | **0.996** | 0.997 | 22.6% | 0.902 | 67.9% → **79.9%** |
| **Sông Mê Kông (Tân Châu)** | +3d | 0.931 | 0.948 | **0.968** | 0.983 | 87.4% | 0.733 | 66.5% → **79.8%** |
| **Sông Mê Kông (Tân Châu)** | +5d | 0.883 | 0.907 | **0.953** | 0.975 | 96.6% | 0.604 | 66.7% → **81.4%** |
| **Sông Mê Kông (Tân Châu)** | +7d | 0.845 | 0.875 | **0.940** | 0.969 | 96.3% | 0.535 | 64.6% → **82.3%** |

Ở chân trời xa, tín hiệu thượng nguồn quyết định rõ rệt khả năng cảnh báo lũ lớn: tại **Sông Mê Kông (+5d)**, bỏ trạm Kratie và mưa thượng nguồn làm `Q95 Flood F1` rơi từ **0.604** xuống **0.277**; tại **Sông Cả (+7d)**, Persistence sụp xuống NSE `0.121` trong khi mô hình Spatial giữ **`0.822`**.

![So sánh NSE giữa Persistence, Local-only và Spatial LightGBM](reports/figures/horizon_nse_ablation.png)

### 2. Kiểm chứng đợt lũ lịch sử bão Yagi (tháng 9/2024 — Sông Hồng)

Đỉnh lũ tháng 9/2024 tại Hà Nội đạt **29.511 m³/s** (gấp đôi các năm bình thường `11.000–15.000 m³/s`). Trên tập holdout năm 2024 ở chân trời **+3 ngày**, Persistence giảm xuống NSE `0.719`, còn Spatial LightGBM giữ **`0.850`** (`Q95 F1 = 0.750`, độ phủ CQR `79.5%`).

![Biểu đồ lũ bão Yagi tháng 9/2024 tại Sông Hồng](reports/figures/yagi_2024_red_river.png)

### 3. Dẫn truyền dòng chảy Mê Kông (Kratie → Tân Châu, +5 ngày)

![Dẫn truyền dòng chảy Mê Kông mùa lũ 2024](reports/figures/mekong_2024_routing.png)

### 4. Hiệu chỉnh bất định bằng Split CQR & Đặc trưng dẫn dắt

Quantile regression gốc bị thu hẹp mạnh độ phủ khi tăng chân trời dự báo (`51.1%–68.0%` so với mục tiêu `80%`). Áp dụng **Split CQR** trong không gian `log1p` trên 365 ngày hiệu chỉnh gần nhất trước mỗi năm kiểm định đưa độ phủ thực nghiệm về sát **`77.5%–82.3%`** trên toàn bộ 12 tổ hợp lưu vực × chân trời.

![Hiệu chỉnh CQR và top đặc trưng quan trọng](reports/figures/cqr_calibration_and_drivers.png)

---

## Error Analysis & Hạn chế hiện tại

1. **Đánh đổi giữa `log1p` và raw target ở đỉnh cực đoan chưa từng xuất hiện:** Biến đổi `log1p` cải thiện nhất quán `RelMAE` và `Q95 Flood F1` ở chân trời `+3d` (ví dụ Sông Hồng `0.803` vs `0.763`), nhưng trên năm lũ vượt khung lịch sử như bão Yagi 2024 (`29.511 m³/s`), mô hình cây bị giới hạn ngoại suy ở vùng đỉnh (`KGE = 0.748` so với `0.951` năm 2022). Kết hợp mô hình tuyến tính/vật lý (residual modeling) hoặc trọng số theo cực trị là hướng cải tiến trực tiếp.
2. **Suy giảm `Q95 F1` ở các năm ít lũ hoặc chân trời `+7d`:** Khi năm kiểm định hầu như không có đỉnh vượt `Q95` lịch sử (ví dụ Sông Hồng năm 2021 đỉnh chỉ `11.614 m³/s` hoặc Mê Kông năm 2023 đỉnh `44.874 m³/s`), chỉ số F1 theo ngưỡng cứng trở nên rất nhạy với vài ngày sai lệch nhỏ quanh ngưỡng.
3. **Chưa mô hình hóa vận hành xả lũ hồ chứa thủy điện:** Dữ liệu GloFAS phản ánh cân bằng thủy văn tự nhiên nhưng không có lịch đóng/mở cửa xả thực tế của hệ thống hồ chứa thượng nguồn (Sơn La, Hòa Bình, Bản Vẽ, thượng lưu Mê Kông).
4. **Giả định Perfect-Prog cho lượng mưa trong cửa sổ dự báo `(t, t + h]`:** Lịch sử 2015–2026 dùng mưa tái phân tích ERA5 trong cửa sổ dẫn truyền, trong khi vận hành thực tế dùng mưa dự báo NWP — sai số dự báo mưa lớn sẽ cộng dồn vào sai số đỉnh lũ ở chân trời `+5d / +7d`.

---

## Cấu trúc thư mục

```text
VN-river-flood/
├── crawlkit.yaml                   # Cấu hình project cho crawlkit
├── adapters/
│   ├── river_discharge.py          # Adapter GloFAS 7 trạm dòng chảy (hạ lưu + thượng nguồn)
│   └── basin_rain.py               # Adapter mưa & ET0 10 điểm thuộc 3 lưu vực
├── vn_flood/
│   ├── config.py                   # Danh mục lưu vực & tọa độ căn khớp lòng sông GloFAS
│   ├── backfill.py                 # Backfill 12 năm (2015–2026) dùng chính parser adapter
│   ├── features.py                 # 59 đặc trưng không gian–thời gian (33 local + 26 upstream)
│   ├── splits.py                   # Annual purged walk-forward CV + calibration slice
│   ├── metrics.py                  # NSE, KGE, RelMAE, Q90/Q95 Flood F1 & CSI, Coverage
│   ├── train.py                    # Huấn luyện theo lưu vực, spatial ablation & Split CQR
│   ├── plots.py                    # Xuất 4 biểu đồ thủy văn & hiệu chỉnh bất định
│   ├── predict.py                  # Dự báo live +1d..+7d đối chiếu GloFAS & cảnh báo Telegram
│   └── cli.py                      # CLI `vnflood`
├── reports/                        # evaluation.md, metrics.json, latest_forecast.json, figures/
├── tests/test_pipeline.py          # Test chống leakage, purge gap, CQR & synthetic E2E
└── .github/workflows/              # CI (ruff + pytest) & cron crawl hằng ngày
```
