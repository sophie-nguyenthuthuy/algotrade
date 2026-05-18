from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timezone

import websockets

logger = logging.getLogger(__name__)

_WS_URL = "wss://stream.binance.com:9443/ws"


@dataclass(frozen=True, slots=True)
class KlineEvent:
    symbol: str
    interval: str
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    is_closed: bool


class BinanceKlineStream:
    """Async iterator over Binance kline ticks.

    Yields one `KlineEvent` per message. `is_closed` is True when the bar
    has finalized — most strategies should only act on closed bars to avoid
    repainting.

    Usage:
        async for ev in BinanceKlineStream("BTCUSDT", "1m"):
            if ev.is_closed:
                handle(ev)
    """

    def __init__(self, symbol: str, interval: str = "1m", ping_interval: int = 20):
        self.symbol = symbol.replace("-", "").replace("/", "").upper()
        self.interval = interval
        self.ping_interval = ping_interval
        self._stream_name = f"{self.symbol.lower()}@kline_{self.interval}"

    async def _connect(self):
        url = f"{_WS_URL}/{self._stream_name}"
        return await websockets.connect(url, ping_interval=self.ping_interval)

    async def __aiter__(self) -> AsyncIterator[KlineEvent]:
        backoff = 1
        while True:
            try:
                async with await self._connect() as ws:
                    logger.info("ws connected: %s", self._stream_name)
                    backoff = 1
                    async for raw in ws:
                        msg = json.loads(raw)
                        k = msg.get("k") or msg
                        if "t" not in k:
                            continue
                        yield KlineEvent(
                            symbol=k.get("s", self.symbol),
                            interval=k.get("i", self.interval),
                            ts=datetime.fromtimestamp(k["t"] / 1000, tz=timezone.utc),
                            open=float(k["o"]),
                            high=float(k["h"]),
                            low=float(k["l"]),
                            close=float(k["c"]),
                            volume=float(k["v"]),
                            is_closed=bool(k.get("x", False)),
                        )
            except (websockets.ConnectionClosed, OSError) as e:
                logger.warning("ws closed (%s) — reconnecting in %ds", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
