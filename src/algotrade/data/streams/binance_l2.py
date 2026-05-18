from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from sortedcontainers import SortedDict
from typing import TYPE_CHECKING

import httpx
import websockets

if TYPE_CHECKING:
    from algotrade.data.streams.binance_depth import DepthSnapshot

logger = logging.getLogger(__name__)

_WS_URL = "wss://stream.binance.com:9443/ws"
_REST_SNAPSHOT = "https://api.binance.com/api/v3/depth"


@dataclass
class L2Book:
    """Full L2 order book maintained in-memory.

    Bids are descending by price (best bid first); asks are ascending
    (best ask first). Updates apply zero-quantity deletes and merge new
    levels. Maintained by `L2OrderBookStream`.
    """

    symbol: str
    last_update_id: int = 0
    bids: SortedDict = field(default_factory=lambda: SortedDict(lambda p: -p))
    asks: SortedDict = field(default_factory=SortedDict)
    last_event_ts: datetime | None = None

    def apply_levels(self, side: str, levels: list[tuple[float, float]]) -> None:
        target = self.bids if side == "bids" else self.asks
        for price, qty in levels:
            if qty == 0:
                target.pop(price, None)
            else:
                target[price] = qty

    def top(self, n: int = 5) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        bids = [(p, self.bids[p]) for p in list(self.bids.keys())[:n]]
        asks = [(p, self.asks[p]) for p in list(self.asks.keys())[:n]]
        return bids, asks

    def mid(self) -> float | None:
        if not self.bids or not self.asks:
            return None
        return (self.bids.keys()[0] + self.asks.keys()[0]) / 2

    def spread_bps(self) -> float | None:
        m = self.mid()
        if m is None or m == 0:
            return None
        return (self.asks.keys()[0] - self.bids.keys()[0]) / m * 1e4

    def imbalance(self, depth: int = 10) -> float | None:
        bid_sz = sum(self.bids[p] for p in list(self.bids.keys())[:depth])
        ask_sz = sum(self.asks[p] for p in list(self.asks.keys())[:depth])
        if bid_sz + ask_sz == 0:
            return None
        return (bid_sz - ask_sz) / (bid_sz + ask_sz)

    def market_impact(self, side: str, notional: float) -> float | None:
        """Estimated VWAP slippage in bps to buy/sell `notional` quote ccy.

        Walks the book taking levels until `notional` is consumed; returns
        (vwap - top_price) / top_price * 1e4. Signed so positive = adverse.
        """
        if notional <= 0:
            return 0.0
        if side == "buy":
            levels = [(self.asks[p], p) for p in self.asks.keys()]
            if not levels:
                return None
            ref = levels[0][1]
        else:
            levels = [(self.bids[p], p) for p in self.bids.keys()]
            if not levels:
                return None
            ref = levels[0][1]
        remaining = notional
        cost = 0.0
        qty = 0.0
        for sz, price in levels:
            take_notional = min(remaining, sz * price)
            take_qty = take_notional / price
            cost += take_qty * price
            qty += take_qty
            remaining -= take_notional
            if remaining <= 0:
                break
        if qty == 0 or remaining > 0:
            return None  # not enough depth to fill
        vwap = cost / qty
        return (vwap - ref) / ref * 1e4 if side == "buy" else (ref - vwap) / ref * 1e4


class L2OrderBookStream:
    """Maintains a reconciled L2 book via Binance's documented procedure.

    Procedure (per Binance docs):
      1. Open WS to `<symbol>@depth@100ms`.
      2. Buffer all incoming events.
      3. Fetch REST snapshot at `/api/v3/depth?limit=1000`.
      4. Drop buffered events with `u < lastUpdateId` (already in snapshot).
      5. First event must have `U <= lastUpdateId+1 <= u`. If not, re-sync.
      6. Apply each subsequent event; require `pu == prev event's u`.

    On gap detection, restarts from step 1.
    """

    def __init__(self, symbol: str, depth_limit: int = 1000, ping_interval: int = 20):
        self.symbol = symbol.replace("-", "").replace("/", "").upper()
        self.depth_limit = depth_limit
        self.ping_interval = ping_interval
        self._stream = f"{self.symbol.lower()}@depth@100ms"

    async def _snapshot(self, client: httpx.AsyncClient) -> dict:
        r = await client.get(_REST_SNAPSHOT, params={"symbol": self.symbol, "limit": self.depth_limit})
        r.raise_for_status()
        return r.json()

    async def __aiter__(self) -> AsyncIterator[L2Book]:
        backoff = 1
        url = f"{_WS_URL}/{self._stream}"
        while True:
            try:
                async with websockets.connect(url, ping_interval=self.ping_interval) as ws, \
                           httpx.AsyncClient(timeout=15) as http:
                    book = L2Book(symbol=self.symbol)
                    buffer: deque[dict] = deque(maxlen=10_000)
                    # buffer events while fetching snapshot
                    async def _buffer_task():
                        async for raw in ws:
                            buffer.append(json.loads(raw))
                    buf_task = asyncio.create_task(_buffer_task())
                    snap = await self._snapshot(http)
                    book.last_update_id = snap["lastUpdateId"]
                    book.apply_levels("bids", [(float(p), float(q)) for p, q in snap["bids"]])
                    book.apply_levels("asks", [(float(p), float(q)) for p, q in snap["asks"]])

                    # apply buffered + live events per Binance spot algorithm:
                    #   • drop events where u <= lastUpdateId (already in snapshot)
                    #   • first kept event must satisfy U <= lastUpdateId+1
                    #   • each subsequent event must have U == prev_u + 1
                    initialized = False
                    prev_u = book.last_update_id
                    while True:
                        if not buffer:
                            await asyncio.sleep(0.01)
                            continue
                        ev = buffer.popleft()
                        u, U = ev.get("u"), ev.get("U")
                        if u is None or U is None:
                            continue
                        if u <= book.last_update_id:
                            continue
                        if not initialized:
                            if U > book.last_update_id + 1:
                                raise RuntimeError(
                                    f"snapshot gap (U={U} > lastUpdateId+1={book.last_update_id+1})"
                                )
                            initialized = True
                        else:
                            if U != prev_u + 1:
                                raise RuntimeError(
                                    f"update gap (U={U} != prev_u+1={prev_u+1})"
                                )
                        book.apply_levels("bids", [(float(p), float(q)) for p, q in ev.get("b", [])])
                        book.apply_levels("asks", [(float(p), float(q)) for p, q in ev.get("a", [])])
                        book.last_update_id = u
                        book.last_event_ts = datetime.now(tz=timezone.utc)
                        prev_u = u
                        yield book
                    # never reached normally; loop terminates by exception
            except (websockets.ConnectionClosed, OSError, RuntimeError) as e:
                logger.warning("l2 stream resyncing (%s) in %ds", e, backoff)
                try:
                    buf_task.cancel()
                except Exception:
                    pass
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
            else:
                backoff = 1
