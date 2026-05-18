from __future__ import annotations

import asyncio
import hashlib
import logging
from collections import deque
from datetime import datetime, timezone

import pandas as pd

from algotrade.data.streams import BinanceKlineStream, KlineEvent
from algotrade.execution.broker import Order, OrderSide, OrderType
from algotrade.execution.paper import PaperBroker
from algotrade.monitoring import MetricsServer, TelegramNotifier
from algotrade.state import JSONStateStore, KillSwitch, RunState, StateStore
from algotrade.strategies.base import Strategy

logger = logging.getLogger(__name__)


class LivePaperTrader:
    """Drive a paper broker from a live websocket feed.

    Maintains a rolling window of closed bars, re-evaluates the strategy on
    each closed bar, and submits a single market order to the paper broker
    whenever the target position differs from the current position.

    Order size is full-equity long/short (matches BacktestEngine semantics).
    """

    def __init__(
        self,
        symbol: str,
        strategy: Strategy,
        interval: str = "1m",
        capital: float = 10_000.0,
        warmup: int = 200,
        fee_bps: float = 10.0,
        notifier: TelegramNotifier | None = None,
        metrics: MetricsServer | None = None,
        seed_bars: pd.DataFrame | None = None,
        state_store: StateStore | None = None,
        kill_switch: KillSwitch | None = None,
        run_id: str | None = None,
        max_drawdown: float | None = None,
    ):
        self.symbol = symbol
        self.strategy = strategy
        self.interval = interval
        self.warmup = warmup
        self.broker = PaperBroker(initial_cash=capital, fee_bps=fee_bps)
        self.notifier = notifier
        self.metrics = metrics
        self.state_store = state_store
        self.kill_switch = kill_switch
        self.max_drawdown = max_drawdown
        self.run_id = run_id or f"{strategy.name}-{symbol}-{datetime.now(tz=timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        self._high_water = capital
        self._halted = False
        self._bars: deque[dict] = deque(maxlen=max(warmup * 4, 500))
        if seed_bars is not None and not seed_bars.empty:
            for _, row in seed_bars.tail(self._bars.maxlen).iterrows():
                self._bars.append(row.to_dict())

        if state_store is not None:
            prior = state_store.load(self.run_id)
            if prior is not None:
                self.broker.cash = prior.cash
                for s, q in prior.positions.items():
                    self.broker._positions[s] = q
                self._high_water = prior.high_water or capital
                self._halted = prior.halted
                logger.info("resumed run %s: cash=%.2f positions=%s", self.run_id, prior.cash, prior.positions)

    def _as_df(self) -> pd.DataFrame:
        return pd.DataFrame(self._bars)

    def _target_qty(self, direction: int, price: float) -> float:
        if direction == 0:
            return 0.0
        notional = self.broker.cash + self._position_value(price)
        return notional * direction / price

    def _position_value(self, price: float) -> float:
        return self.broker.positions().get(self.symbol, 0.0) * price

    def _rebalance(self, target_direction: int, price: float, ts: datetime) -> None:
        current_qty = self.broker.positions().get(self.symbol, 0.0)
        current_dir = (current_qty > 0) - (current_qty < 0)
        if current_dir == target_direction:
            return

        if current_qty != 0:
            side = OrderSide.SELL if current_qty > 0 else OrderSide.BUY
            self._submit(side, abs(current_qty), price, ts, reason="close")

        if target_direction != 0:
            self.broker.set_mark(self.symbol, price)
            qty = abs(self._target_qty(target_direction, price))
            if qty > 0:
                side = OrderSide.BUY if target_direction > 0 else OrderSide.SELL
                self._submit(side, qty, price, ts, reason="open")

    def _client_id(self, ts: datetime, side: OrderSide, qty: float) -> str:
        seed = f"{self.run_id}|{ts.isoformat()}|{side.value}|{qty:.10f}|{self.symbol}"
        return hashlib.sha256(seed.encode()).hexdigest()[:20]

    def _submit(self, side: OrderSide, qty: float, price: float, ts: datetime, reason: str) -> None:
        cid = self._client_id(ts, side, qty)
        if self.state_store and self.state_store.has_order(self.run_id, cid):
            logger.info("skipping duplicate order cid=%s (idempotent)", cid)
            return
        self.broker.set_mark(self.symbol, price)
        order = Order(symbol=self.symbol, side=side, qty=qty, type=OrderType.MARKET,
                      client_order_id=cid)
        filled = self.broker.submit(order)
        logger.info(
            "[%s] %s %s %.6f @ %.4f (%s) equity=%.2f",
            ts.isoformat(), reason, side.value, filled.filled_qty,
            filled.avg_fill_price, self.symbol, self.broker.equity(),
        )
        if self.state_store:
            self.state_store.add_order(self.run_id, cid)
            self.state_store.record_fill(
                self.run_id,
                {"symbol": self.symbol, "side": side.value, "qty": filled.filled_qty,
                 "price": filled.avg_fill_price, "reason": reason, "client_order_id": cid},
            )
        if self.notifier:
            self.notifier.alert_fill(self.symbol, side.value, filled.filled_qty, filled.avg_fill_price)
        if self.metrics:
            self.metrics.fills_total.labels(strategy=self.strategy.name, side=side.value).inc()

    def _check_circuit_breakers(self, price: float, ts: datetime) -> bool:
        """Returns True if trading is allowed; False if halted/flattened."""
        if self.kill_switch and self.kill_switch.engaged():
            if not self._halted:
                logger.warning("KILL SWITCH engaged — flattening")
                if self.notifier:
                    self.notifier.alert_error("kill_switch", "engaged — flattening")
            self._rebalance(0, price, ts)
            self._halted = True
            return False

        equity = self.broker.equity()
        self._high_water = max(self._high_water, equity)
        if self.max_drawdown is not None and self._high_water > 0:
            dd = equity / self._high_water - 1.0
            if dd <= -abs(self.max_drawdown):
                if not self._halted:
                    logger.warning("DD breaker tripped at %.2f%%", dd * 100)
                    if self.notifier:
                        self.notifier.alert_drawdown(self.strategy.name, dd, self.max_drawdown)
                self._rebalance(0, price, ts)
                self._halted = True
                return False
        return True

    def _persist(self) -> None:
        if not self.state_store:
            return
        st = RunState(
            run_id=self.run_id,
            strategy=self.strategy.name,
            symbol=self.symbol,
            cash=self.broker.cash,
            positions=dict(self.broker.positions()),
            last_bar_ts=self._bars[-1]["ts"].isoformat() if self._bars else None,
            high_water=self._high_water,
            halted=self._halted,
        )
        self.state_store.save(st)

    def on_bar(self, event: KlineEvent) -> None:
        if not event.is_closed:
            self.broker.set_mark(self.symbol, event.close)
            return
        self._bars.append(
            {"ts": event.ts, "open": event.open, "high": event.high,
             "low": event.low, "close": event.close, "volume": event.volume}
        )
        if len(self._bars) < self.warmup:
            return

        if not self._check_circuit_breakers(event.close, event.ts):
            self._persist()
            return

        df = self._as_df()
        signal = int(self.strategy.generate(df).iloc[-1])
        self._rebalance(signal, event.close, event.ts)
        self._persist()

        if self.metrics:
            self.metrics.equity.labels(strategy=self.strategy.name).set(self.broker.equity())
            self.metrics.open_positions.labels(strategy=self.strategy.name).set(
                len(self.broker.positions())
            )

    async def run(self) -> None:
        stream = BinanceKlineStream(symbol=self.symbol, interval=self.interval)
        if self.metrics:
            self.metrics.start()
        async for event in stream:
            try:
                self.on_bar(event)
            except Exception as e:  # noqa: BLE001
                logger.exception("on_bar failed")
                if self.notifier:
                    self.notifier.alert_error("live_paper", str(e))
                if self.metrics:
                    self.metrics.errors_total.labels(source="live_paper").inc()
                await asyncio.sleep(0)
