"""Daily rainfall & FAO evapotranspiration across downstream + upstream catchment points."""
from __future__ import annotations

from urllib.parse import parse_qs, urlparse

from crawlkit import Adapter, RawResponse
from pydantic import BaseModel

from vn_flood.config import RAIN_POINTS

DAILY_VARS = "precipitation_sum,rain_sum,et0_fao_evapotranspiration,temperature_2m_mean"

LIVE_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude={lat}&longitude={lon}&daily={vars}"
    "&past_days=14&forecast_days=10&timezone=Asia%2FBangkok&_point={point}"
)

ARCHIVE_URL = (
    "https://archive-api.open-meteo.com/v1/archive"
    "?latitude={lat}&longitude={lon}&daily={vars}"
    "&start_date={start}&end_date={end}&timezone=Asia%2FBangkok&_point={point}"
)


class RainDay(BaseModel):
    point: str
    date: str
    precipitation_sum: float | None = None
    rain_sum: float | None = None
    et0_fao_evapotranspiration: float | None = None
    temperature_2m_mean: float | None = None


class BasinRain(Adapter):
    name = "basin_rain"
    description = "Open-Meteo daily rainfall & ET0 across 10 basin catchment points."
    schema = RainDay
    min_delay = 0.4
    respect_robots = False

    def seeds(self) -> list[str]:
        return [
            LIVE_URL.format(lat=lat, lon=lon, vars=DAILY_VARS, point=pt)
            for pt, (lat, lon) in RAIN_POINTS.items()
        ]

    @staticmethod
    def historical_url(point: str, start_date: str, end_date: str) -> str:
        lat, lon = RAIN_POINTS[point]
        return ARCHIVE_URL.format(
            lat=lat, lon=lon, vars=DAILY_VARS, start=start_date, end=end_date, point=point
        )

    def parse(self, raw: RawResponse) -> list[RainDay]:
        qs = parse_qs(urlparse(raw.url).query)
        point = qs.get("_point", ["unknown"])[0]
        d = raw.json()["daily"]
        rows = zip(
            d["time"],
            d["precipitation_sum"],
            d["rain_sum"],
            d["et0_fao_evapotranspiration"],
            d["temperature_2m_mean"],
            strict=False,
        )
        return [
            RainDay(
                point=point,
                date=dt,
                precipitation_sum=p,
                rain_sum=r,
                et0_fao_evapotranspiration=et0,
                temperature_2m_mean=tmean,
            )
            for dt, p, r, et0, tmean in rows
            if p is not None
        ]

    def key(self, record: RainDay) -> str:
        return f"{record.point}|{record.date}"


ADAPTER = BasinRain
