from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

from algotrade.execution.broker import Broker, Order, OrderSide, OrderType


class PaperBroker(Broker):
    """In-memory paper broker. Marks orders filled at the current price tick
    supplied via `set_mark(symbol, price)` (or pass `price_fn` at init).
    Suitable for driving live-paper trading against a real data feed.
    """

    def __init__(
        self,
        initial_cash: float = 10_000.0,
        fee_bps: float = 10.0,
        price_fn: Callable[[str], float] | None = None,
    ):
        self.cash = float(initial_cash)
        self.fee_bps = float(fee_bps)
        self._marks: dict[str, float] = {}
        self._positions: dict[str, float] = defaultdict(float)
        self._orders: dict[str, Order] = {}
        self._price_fn = price_fn

    def set_mark(self, symbol: str, price: float) -> None:
        self._marks[symbol] = float(price)

    def _price(self, symbol: str) -> float:
        if symbol in self._marks:
            return self._marks[symbol]
        if self._price_fn is not None:
            return float(self._price_fn(symbol))
        raise RuntimeError(f"no mark price for {symbol}")

    def submit(self, order: Order) -> Order:
        price = order.limit_price if order.type == OrderType.LIMIT else self._price(order.symbol)
        signed_qty = order.qty if order.side == OrderSide.BUY else -order.qty
        notional = abs(signed_qty) * price
        fee = notional * (self.fee_bps / 1e4)

        self.cash -= signed_qty * price + fee
        self._positions[order.symbol] += signed_qty

        order.filled_qty = abs(signed_qty)
        order.avg_fill_price = price
        order.status = "FILLED"
        self._orders[order.id] = order
        return order

    def cancel(self, order_id: str) -> None:
        if order_id in self._orders and self._orders[order_id].status == "NEW":
            self._orders[order_id].status = "CANCELED"

    def positions(self) -> dict[str, float]:
        return {s: q for s, q in self._positions.items() if q != 0}

    def equity(self) -> float:
        mark_value = sum(qty * self._marks.get(sym, 0.0) for sym, qty in self._positions.items())
        return self.cash + mark_value
