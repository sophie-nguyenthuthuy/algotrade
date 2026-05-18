from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pandas as pd

from algotrade.data.base import DataSource

_KLINE_URL = "https://api.binance.com/api/v3/klines"
_MAX_LIMIT = 1000


class BinanceSource(DataSource):
    """Public REST OHLCV fetcher. No API key needed for klines."""

    name = "binance"

    _INTERVAL_MAP = {
        "1m": "1m",
        "5m": "5m",
        "15m": "15m",
        "1h": "1h",
        "4h": "4h",
        "1d": "1d",
        "1wk": "1w",
    }

    def fetch(
        self,
        symbol: str,
        start: datetime,
        end: datetime | None = None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        symbol = symbol.replace("-", "").replace("/", "").upper()
        bn_interval = self._INTERVAL_MAP.get(interval, interval)
        end = end or datetime.now(tz=timezone.utc)
        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)

        rows: list[list] = []
        cursor = start_ms
        with httpx.Client(timeout=30) as client:
            while cursor < end_ms:
                resp = client.get(
                    _KLINE_URL,
                    params={
                        "symbol": symbol,
                        "interval": bn_interval,
                        "startTime": cursor,
                        "endTime": end_ms,
                        "limit": _MAX_LIMIT,
                    },
                )
                resp.raise_for_status()
                batch = resp.json()
                if not batch:
                    break
                rows.extend(batch)
                last_close = batch[-1][6]
                if last_close <= cursor:
                    break
                cursor = last_close + 1
                if len(batch) < _MAX_LIMIT:
                    break

        if not rows:
            raise RuntimeError(f"binance returned no klines for {symbol}")

        df = pd.DataFrame(
            rows,
            columns=[
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "trades", "taker_buy_base",
                "taker_buy_quote", "ignore",
            ],
        )
        df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = df[col].astype(float)
        return self._normalize(df)
