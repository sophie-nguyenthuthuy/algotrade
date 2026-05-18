"""Binance testnet broker — wired up but disabled until credentials present.

This is a thin adapter over python-binance for spot testnet. Real order routing
is gated behind an explicit `live=True` flag and presence of testnet API keys.
"""

from __future__ import annotations

from algotrade.config import settings
from algotrade.execution.broker import Broker, Order, OrderSide, OrderType


class BinanceTestnetBroker(Broker):
    BASE_URL = "https://testnet.binance.vision/api"

    def __init__(self, live: bool = False):
        if not live:
            raise RuntimeError(
                "BinanceTestnetBroker disabled. Pass live=True and set "
                "BINANCE_TESTNET_KEY / BINANCE_TESTNET_SECRET in .env"
            )
        if not (settings.binance_testnet_key and settings.binance_testnet_secret):
            raise RuntimeError("Binance testnet credentials missing in environment")

        from binance.client import Client  # imported lazily

        self.client = Client(
            api_key=settings.binance_testnet_key,
            api_secret=settings.binance_testnet_secret,
            testnet=True,
        )

    def submit(self, order: Order) -> Order:
        side = "BUY" if order.side == OrderSide.BUY else "SELL"
        if order.type == OrderType.MARKET:
            resp = self.client.create_order(
                symbol=order.symbol, side=side, type="MARKET", quantity=order.qty
            )
        else:
            if order.limit_price is None:
                raise ValueError("LIMIT order requires limit_price")
            resp = self.client.create_order(
                symbol=order.symbol,
                side=side,
                type="LIMIT",
                timeInForce="GTC",
                quantity=order.qty,
                price=str(order.limit_price),
            )
        order.id = str(resp.get("orderId", order.id))
        order.status = resp.get("status", "NEW")
        fills = resp.get("fills", [])
        if fills:
            qty = sum(float(f["qty"]) for f in fills)
            cost = sum(float(f["qty"]) * float(f["price"]) for f in fills)
            order.filled_qty = qty
            order.avg_fill_price = cost / qty if qty else 0.0
        return order

    def cancel(self, order_id: str) -> None:
        raise NotImplementedError("cancel: implement per-symbol via client.cancel_order")

    def positions(self) -> dict[str, float]:
        account = self.client.get_account()
        return {b["asset"]: float(b["free"]) for b in account["balances"] if float(b["free"]) > 0}

    def equity(self) -> float:
        raise NotImplementedError("equity: requires quote-asset valuation, wire up later")
