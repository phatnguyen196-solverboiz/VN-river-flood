"""12-year historical backfill (2015–present) reusing the exact crawlkit adapters."""
from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd
from crawlkit import load_adapter
from crawlkit.core.fetcher import HttpFetcher

from .config import DEFAULT_DATA_DIR, RAIN_POINTS, RIVER_GAUGES

log = logging.getLogger("vn_flood.backfill")


def _chunks(start: date, end: date, years: int = 4) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    cur = start
    while cur <= end:
        nxt = min(date(cur.year + years, cur.month, min(cur.day, 28)) - timedelta(days=1), end)
        out.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt + timedelta(days=1)
    return out


def _backfill_one(
    adapter_name: str,
    entities: list[str],
    key_col: str,
    start_date: str,
    end_date: str | None,
    data_dir: Path,
) -> Path:
    adapter = load_adapter(adapter_name)
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date) if end_date else (date.today() - timedelta(days=5))
    chunks = _chunks(start, end, years=4)

    fetcher = HttpFetcher(min_delay=0.35, respect_robots=False, retries=4, timeout=45.0)
    rows: list[dict] = []
    try:
        for ent in entities:
            for cs, ce in chunks:
                url = adapter.historical_url(ent, cs, ce)
                raw = fetcher.fetch(url)
                parsed = adapter.parse(raw)
                rows.extend(r.model_dump() for r in parsed)
                log.info("%s [%s] %s..%s -> %d rows", adapter_name, ent, cs, ce, len(parsed))
    finally:
        fetcher.close()

    df = pd.DataFrame(rows).drop_duplicates(subset=[key_col, "date"], keep="last")
    df = df.sort_values([key_col, "date"]).reset_index(drop=True)
    out = Path(data_dir) / "backfill" / f"{adapter_name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("_df", df)
    con.execute(f"COPY _df TO '{out.as_posix()}' (FORMAT parquet)")
    return out


def backfill_all(
    start_date: str = "2015-01-01",
    end_date: str | None = None,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> dict[str, Path]:
    return {
        "river_discharge": _backfill_one(
            "river_discharge",
            list(RIVER_GAUGES),
            "station",
            start_date,
            end_date,
            data_dir,
        ),
        "basin_rain": _backfill_one(
            "basin_rain",
            list(RAIN_POINTS),
            "point",
            start_date,
            end_date,
            data_dir,
        ),
    }
