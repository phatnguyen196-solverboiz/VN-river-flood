"""Daily river discharge for 7 GloFAS-snapped Vietnam/Mekong gauges (Open-Meteo Flood API)."""
from __future__ import annotations

from urllib.parse import parse_qs, urlparse

from crawlkit import Adapter, RawResponse
from pydantic import BaseModel

from vn_flood.config import RIVER_GAUGES

LIVE_URL = (
    "https://flood-api.open-meteo.com/v1/flood"
    "?latitude={lat}&longitude={lon}"
    "&daily=river_discharge,river_discharge_mean,river_discharge_median,"
    "river_discharge_p75,river_discharge_p25"
    "&past_days=14&forecast_days=10&_station={station}"
)

ARCHIVE_URL = (
    "https://flood-api.open-meteo.com/v1/flood"
    "?latitude={lat}&longitude={lon}"
    "&daily=river_discharge"
    "&start_date={start}&end_date={end}&_station={station}"
)


class DischargeDay(BaseModel):
    station: str
    date: str
    river_discharge: float | None = None
    river_discharge_mean: float | None = None
    river_discharge_p75: float | None = None
    river_discharge_p25: float | None = None


class RiverDischarge(Adapter):
    name = "river_discharge"
    description = "Open-Meteo GloFAS daily river discharge across 7 downstream & upstream gauges."
    schema = DischargeDay
    min_delay = 0.4
    respect_robots = False

    def seeds(self) -> list[str]:
        return [
            LIVE_URL.format(lat=lat, lon=lon, station=st)
            for st, (lat, lon) in RIVER_GAUGES.items()
        ]

    @staticmethod
    def historical_url(station: str, start_date: str, end_date: str) -> str:
        lat, lon = RIVER_GAUGES[station]
        return ARCHIVE_URL.format(
            lat=lat, lon=lon, start=start_date, end=end_date, station=station
        )

    def parse(self, raw: RawResponse) -> list[DischargeDay]:
        qs = parse_qs(urlparse(raw.url).query)
        station = qs.get("_station", ["unknown"])[0]
        d = raw.json()["daily"]
        times = d["time"]
        q = d["river_discharge"]
        q_mean = d.get("river_discharge_mean", [None] * len(times))
        q_p75 = d.get("river_discharge_p75", [None] * len(times))
        q_p25 = d.get("river_discharge_p25", [None] * len(times))
        return [
            DischargeDay(
                station=station,
                date=dt,
                river_discharge=val,
                river_discharge_mean=qm,
                river_discharge_p75=qp75,
                river_discharge_p25=qp25,
            )
            for dt, val, qm, qp75, qp25 in zip(times, q, q_mean, q_p75, q_p25, strict=False)
            if val is not None
        ]

    def key(self, record: DischargeDay) -> str:
        return f"{record.station}|{record.date}"


ADAPTER = RiverDischarge
