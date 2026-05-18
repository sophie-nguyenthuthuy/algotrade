from __future__ import annotations

from datetime import datetime

import pandas as pd

_BARS_DDL = """
CREATE TABLE IF NOT EXISTS bars (
    source   TEXT NOT NULL,
    symbol   TEXT NOT NULL,
    interval TEXT NOT NULL,
    ts       TIMESTAMPTZ NOT NULL,
    open     DOUBLE PRECISION,
    high     DOUBLE PRECISION,
    low      DOUBLE PRECISION,
    close    DOUBLE PRECISION,
    volume   DOUBLE PRECISION,
    PRIMARY KEY (source, symbol, interval, ts)
)
"""

_HYPERTABLE = "SELECT create_hypertable('bars', 'ts', if_not_exists => TRUE, migrate_data => TRUE)"
_TS_EXT = "CREATE EXTENSION IF NOT EXISTS timescaledb"


class TimescaleBarStore:
    """Postgres + TimescaleDB-backed bar store.

    API-compatible with `BarStore` (DuckDB). Use when:
      • multiple processes/services need to read/write bars concurrently
      • you want native time-series compression + retention policies
      • bars > a few GB make DuckDB's single-file model unwieldy

    Falls back to plain Postgres if the timescaledb extension is unavailable
    (the table works fine without hypertables, just no compression/chunking).
    """

    def __init__(self, dsn: str, use_timescale: bool = True):
        from sqlalchemy import create_engine, text

        self.engine = create_engine(dsn, future=True)
        self._text = text
        with self.engine.begin() as con:
            if use_timescale:
                try:
                    con.execute(text(_TS_EXT))
                except Exception:
                    pass  # extension not available — falls back to plain pg
            con.execute(text(_BARS_DDL))
            if use_timescale:
                try:
                    con.execute(text(_HYPERTABLE))
                except Exception:
                    pass

    def upsert(self, source: str, symbol: str, interval: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        rows = df.assign(source=source, symbol=symbol, interval=interval)[
            ["source", "symbol", "interval", "ts", "open", "high", "low", "close", "volume"]
        ].to_dict("records")
        sql = self._text("""
            INSERT INTO bars (source, symbol, interval, ts, open, high, low, close, volume)
            VALUES (:source, :symbol, :interval, :ts, :open, :high, :low, :close, :volume)
            ON CONFLICT (source, symbol, interval, ts) DO UPDATE SET
                open = EXCLUDED.open,
                high = EXCLUDED.high,
                low  = EXCLUDED.low,
                close= EXCLUDED.close,
                volume=EXCLUDED.volume
        """)
        with self.engine.begin() as con:
            con.execute(sql, rows)
        return len(rows)

    def load(
        self,
        symbol: str,
        interval: str = "1d",
        source: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        clauses = ["symbol = :sym", "interval = :iv"]
        params: dict = {"sym": symbol, "iv": interval}
        if source:
            clauses.append("source = :src")
            params["src"] = source
        if start:
            clauses.append("ts >= :st")
            params["st"] = start
        if end:
            clauses.append("ts <= :en")
            params["en"] = end
        sql = self._text(
            f"SELECT ts, open, high, low, close, volume FROM bars "
            f"WHERE {' AND '.join(clauses)} ORDER BY ts"
        )
        with self.engine.begin() as con:
            return pd.read_sql(sql, con, params=params)

    def symbols(self) -> pd.DataFrame:
        sql = self._text(
            "SELECT source, symbol, interval, COUNT(*) AS bars, "
            "MIN(ts) AS first, MAX(ts) AS last "
            "FROM bars GROUP BY 1,2,3 ORDER BY 1,2,3"
        )
        with self.engine.begin() as con:
            return pd.read_sql(sql, con)
