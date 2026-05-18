from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from algotrade.data.base import DataSource


class YahooSource(DataSource):
    name = "yahoo"

    _INTERVAL_MAP = {
        "1m": "1m",
        "5m": "5m",
        "15m": "15m",
        "1h": "1h",
        "1d": "1d",
        "1wk": "1wk",
    }

    def fetch(
        self,
        symbol: str,
        start: datetime,
        end: datetime | None = None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        import yfinance as yf

        yf_interval = self._INTERVAL_MAP.get(interval, interval)
        end = end or datetime.now(tz=timezone.utc)
        df = yf.download(
            symbol,
            start=start,
            end=end,
            interval=yf_interval,
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        if df.empty:
            raise RuntimeError(f"yahoo returned no data for {symbol}")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index().rename(
            columns={
                "Date": "ts",
                "Datetime": "ts",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )
        return self._normalize(df)
