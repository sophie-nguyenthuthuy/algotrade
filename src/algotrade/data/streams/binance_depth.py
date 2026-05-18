from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timezone

import websockets

logger = logging.getLogger(__name__)

_WS_URL = "wss://stream.binance.com:9443/ws"


@dataclass
class DepthSnapshot:
    symbol: str
    ts: datetime
    bids: list[tuple[float, float]] = field(default_factory=list)
    asks: list[tuple[float, float]] = field(default_factory=list)

    def mid(self) -> float | None:
        if not self.bids or not self.asks:
            return None
        return (self.bids[0][0] + self.asks[0][0]) / 2

    def spread_bps(self) -> float | None:
        m = self.mid()
        if m is None or m == 0:
            return None
        return (self.asks[0][0] - self.bids[0][0]) / m * 1e4

    def imbalance(self, depth: int = 5) -> float | None:
        """Order book imbalance over the top `depth` levels.

        OFI = (Σ bid_size - Σ ask_size) / (Σ bid_size + Σ ask_size)
        in [-1, +1]. Positive → buy pressure.
        """
        bid_sz = sum(q for _, q in self.bids[:depth])
        ask_sz = sum(q for _, q in self.asks[:depth])
        if bid_sz + ask_sz == 0:
            return None
        return (bid_sz - ask_sz) / (bid_sz + ask_sz)


class BinanceDepthStream:
    """Streams partial-book depth snapshots (top 5/10/20 levels).

    For full L2 you'd need to reconcile with the REST snapshot + diff
    stream; this lighter feed is enough for OFI-style features.

    Usage:
        async for snap in BinanceDepthStream("BTCUSDT", levels=5):
            print(snap.imbalance(), snap.spread_bps())
    """

    def __init__(self, symbol: str, levels: int = 5, update_ms: int = 1000, ping_interval: int = 20):
        if levels not in (5, 10, 20):
            raise ValueError("levels must be 5, 10, or 20")
        if update_ms not in (100, 1000):
            raise ValueError("update_ms must be 100 or 1000")
        self.symbol = symbol.replace("-", "").replace("/", "").upper()
        self.levels = levels
        self.update_ms = update_ms
        self.ping_interval = ping_interval
        speed = "100ms" if update_ms == 100 else "1000ms"
        self._stream = f"{self.symbol.lower()}@depth{levels}@{speed}"

    async def __aiter__(self) -> AsyncIterator[DepthSnapshot]:
        backoff = 1
        url = f"{_WS_URL}/{self._stream}"
        while True:
            try:
                async with websockets.connect(url, ping_interval=self.ping_interval) as ws:
                    backoff = 1
                    async for raw in ws:
                        msg = json.loads(raw)
                        bids = msg.get("bids") or msg.get("b") or []
                        asks = msg.get("asks") or msg.get("a") or []
                        yield DepthSnapshot(
                            symbol=self.symbol,
                            ts=datetime.now(tz=timezone.utc),
                            bids=[(float(p), float(q)) for p, q in bids],
                            asks=[(float(p), float(q)) for p, q in asks],
                        )
            except (websockets.ConnectionClosed, OSError) as e:
                logger.warning("depth ws closed (%s) — reconnecting in %ds", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
