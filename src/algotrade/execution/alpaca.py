"""Alpaca broker adapter (live/paper crypto + US equities).

Wraps `alpaca-py`. Defaults to the paper-trading endpoint, which is a real
broker behind a paper account — you get genuine order routing, market
data, and execution feedback without risking capital. Switch to live by
passing `paper=False` and providing live API keys.

Env vars:
    ALPACA_API_KEY       (or pass api_key=...)
    ALPACA_API_SECRET    (or pass api_secret=...)
"""

from __future__ import annotations

import logging
import os

from algotrade.execution.broker import Broker, Order, OrderSide, OrderType

logger = logging.getLogger(__name__)


class AlpacaBroker(Broker):
    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        paper: bool = True,
        asset_class: str = "crypto",
    ):
        self.api_key = api_key or os.environ.get("ALPACA_API_KEY", "")
        self.api_secret = api_secret or os.environ.get("ALPACA_API_SECRET", "")
        if not (self.api_key and self.api_secret):
            raise RuntimeError(
                "ALPACA_API_KEY / ALPACA_API_SECRET missing — sign up at "
                "https://alpaca.markets and add the keys to .env"
            )
        self.paper = paper
        self.asset_class = asset_class

        from alpaca.trading.client import TradingClient

        self._client = TradingClient(
            api_key=self.api_key,
            secret_key=self.api_secret,
            paper=paper,
        )

    def submit(self, order: Order) -> Order:
        from alpaca.trading.enums import OrderSide as AS, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest

        side = AS.BUY if order.side == OrderSide.BUY else AS.SELL
        tif = TimeInForce.GTC if self.asset_class == "crypto" else TimeInForce.DAY

        if order.type == OrderType.MARKET:
            req = MarketOrderRequest(
                symbol=order.symbol, qty=order.qty, side=side,
                time_in_force=tif, client_order_id=order.client_order_id,
            )
        else:
            if order.limit_price is None:
                raise ValueError("LIMIT order requires limit_price")
            req = LimitOrderRequest(
                symbol=order.symbol, qty=order.qty, side=side,
                time_in_force=tif, limit_price=order.limit_price,
                client_order_id=order.client_order_id,
            )
        resp = self._client.submit_order(req)
        order.id = str(resp.id)
        order.status = str(getattr(resp, "status", "submitted")).upper()
        if getattr(resp, "filled_qty", None):
            order.filled_qty = float(resp.filled_qty)
        if getattr(resp, "filled_avg_price", None):
            order.avg_fill_price = float(resp.filled_avg_price)
        return order

    def cancel(self, order_id: str) -> None:
        self._client.cancel_order_by_id(order_id)

    def positions(self) -> dict[str, float]:
        try:
            positions = self._client.get_all_positions()
        except Exception as e:  # noqa: BLE001
            logger.warning("alpaca positions fetch failed: %s", e)
            return {}
        return {p.symbol: float(p.qty) for p in positions}

    def equity(self) -> float:
        acct = self._client.get_account()
        return float(acct.equity)

    def account(self) -> dict:
        a = self._client.get_account()
        return {
            "equity": float(a.equity),
            "buying_power": float(a.buying_power),
            "cash": float(a.cash),
            "status": str(a.status),
            "paper": self.paper,
        }
