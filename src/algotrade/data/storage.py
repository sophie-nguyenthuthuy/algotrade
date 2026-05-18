from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

from algotrade.config import settings


class BarStore:
    """DuckDB-backed OHLCV store. One table: bars(source, symbol, interval, ts, ohlcv)."""

    def __init__(self, path: Path | None = None):
        self.path = path or settings.db_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _conn(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.path))

    def _init_schema(self) -> None:
        with self._conn() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS bars (
                    source   VARCHAR NOT NULL,
                    symbol   VARCHAR NOT NULL,
                    interval VARCHAR NOT NULL,
                    ts       TIMESTAMPTZ NOT NULL,
                    open     DOUBLE,
                    high     DOUBLE,
                    low      DOUBLE,
                    close    DOUBLE,
                    volume   DOUBLE,
                    PRIMARY KEY (source, symbol, interval, ts)
                )
                """
            )

    def upsert(self, source: str, symbol: str, interval: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        staged = df.copy()
        staged.insert(0, "interval", interval)
        staged.insert(0, "symbol", symbol)
        staged.insert(0, "source", source)
        with self._conn() as con:
            con.register("staged", staged)
            con.execute(
                """
                INSERT INTO bars
                SELECT source, symbol, interval, ts, open, high, low, close, volume FROM staged
                ON CONFLICT (source, symbol, interval, ts) DO UPDATE SET
                    open = EXCLUDED.open,
                    high = EXCLUDED.high,
                    low  = EXCLUDED.low,
                    close= EXCLUDED.close,
                    volume=EXCLUDED.volume
                """
            )
        return len(staged)

    def load(
        self,
        symbol: str,
        interval: str = "1d",
        source: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        clauses = ["symbol = ?", "interval = ?"]
        params: list = [symbol, interval]
        if source:
            clauses.append("source = ?")
            params.append(source)
        if start:
            clauses.append("ts >= ?")
            params.append(start)
        if end:
            clauses.append("ts <= ?")
            params.append(end)
        sql = f"""
            SELECT ts, open, high, low, close, volume
            FROM bars
            WHERE {' AND '.join(clauses)}
            ORDER BY ts
        """
        with self._conn() as con:
            return con.execute(sql, params).df()

    def symbols(self) -> pd.DataFrame:
        with self._conn() as con:
            return con.execute(
                "SELECT source, symbol, interval, COUNT(*) AS bars, MIN(ts) AS first, MAX(ts) AS last "
                "FROM bars GROUP BY 1,2,3 ORDER BY 1,2,3"
            ).df()
