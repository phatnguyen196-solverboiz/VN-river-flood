"""Hydrological basin registry: GloFAS-snapped mainstem gauges & upstream rainfall catchments."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BasinSpec:
    basin_id: str
    label: str
    downstream_gauge: str
    upstream_gauges: tuple[str, ...]
    local_rain: str
    upstream_rain: tuple[str, ...]


# All river gauge coordinates snapped directly onto the GloFAS 0.05° river mainstem grid
RIVER_GAUGES: dict[str, tuple[float, float]] = {
    # Red River Basin (Northern Vietnam)
    "red_hanoi": (21.00, 105.80),        # Downstream: Red River at Hanoi
    "red_up_yenbai": (21.65, 104.88),    # Upstream: Thao River at Yen Bai
    "red_up_hoabinh": (20.87, 105.28),   # Upstream: Da River at Hoa Binh
    # Ca / Lam River Basin (North-Central Vietnam)
    "ca_vinh": (18.62, 105.68),          # Downstream: Ca River near Vinh
    "ca_up_concuong": (18.99, 104.93),   # Upstream: Ca River at Con Cuong
    # Mekong River Basin (Mekong Delta)
    "mekong_tanchau": (10.75, 105.29),   # Downstream: Mekong entering Vietnam (Tan Chau)
    "mekong_kratie": (12.43, 105.97),    # Upstream: Mekong mainstem at Kratie, Cambodia
}

# Catchment meteorology points (downstream + upstream headwaters)
RAIN_POINTS: dict[str, tuple[float, float]] = {
    # Red River
    "rain_hanoi": (21.00, 105.80),
    "rain_laocai": (22.48, 103.97),
    "rain_sonla": (21.33, 103.91),
    "rain_hagiang": (22.82, 104.98),
    # Ca River
    "rain_vinh": (18.62, 105.68),
    "rain_tuongduong": (19.28, 104.43),
    "rain_xiangkhouang": (19.45, 103.35),
    # Mekong
    "rain_tanchau": (10.75, 105.29),
    "rain_stungtreng": (13.52, 105.97),
    "rain_pakse": (15.12, 105.80),
}

BASINS: tuple[BasinSpec, ...] = (
    BasinSpec(
        basin_id="red_river",
        label="Red River (Hà Nội)",
        downstream_gauge="red_hanoi",
        upstream_gauges=("red_up_yenbai", "red_up_hoabinh"),
        local_rain="rain_hanoi",
        upstream_rain=("rain_laocai", "rain_sonla", "rain_hagiang"),
    ),
    BasinSpec(
        basin_id="ca_river",
        label="Cả River (Nghệ An)",
        downstream_gauge="ca_vinh",
        upstream_gauges=("ca_up_concuong",),
        local_rain="rain_vinh",
        upstream_rain=("rain_tuongduong", "rain_xiangkhouang"),
    ),
    BasinSpec(
        basin_id="mekong",
        label="Mekong River (Tân Châu)",
        downstream_gauge="mekong_tanchau",
        upstream_gauges=("mekong_kratie",),
        local_rain="rain_tanchau",
        upstream_rain=("rain_stungtreng", "rain_pakse"),
    ),
)

BASIN_MAP: dict[str, BasinSpec] = {b.basin_id: b for b in BASINS}
HORIZONS: tuple[int, ...] = (1, 3, 5, 7)  # forecast lead times in days

DEFAULT_DATA_DIR = Path("data")
DEFAULT_MODELS_DIR = Path("models")
DEFAULT_REPORTS_DIR = Path("reports")
