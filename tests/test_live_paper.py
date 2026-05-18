from datetime import datetime, timedelta, timezone

import pandas as pd

from algotrade.data.streams import KlineEvent
from algotrade.execution import LivePaperTrader
from algotrade.strategies import Momentum


def _ev(ts: datetime, price: float, closed: bool) -> KlineEvent:
    return KlineEvent(
        symbol="BTCUSDT", interval="1m", ts=ts,
        open=price, high=price * 1.001, low=price * 0.999,
        close=price, volume=10.0, is_closed=closed,
    )


def _seed(n: int = 300) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=n, freq="1min", tz="UTC")
    prices = [100.0 + i * 0.01 for i in range(n)]
    return pd.DataFrame({
        "ts": idx, "open": prices, "high": prices, "low": prices,
        "close": prices, "volume": [10.0] * n,
    })


def test_live_paper_no_action_before_warmup():
    trader = LivePaperTrader(
        symbol="BTCUSDT",
        strategy=Momentum(fast=5, slow=20),
        warmup=100,
        capital=10_000,
    )
    t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for i in range(50):
        trader.on_bar(_ev(t0 + timedelta(minutes=i), 100 + i, closed=True))
    assert trader.broker.positions() == {}


def test_live_paper_enters_long_on_uptrend():
    seed = _seed(300)
    trader = LivePaperTrader(
        symbol="BTCUSDT",
        strategy=Momentum(fast=5, slow=20),
        warmup=100,
        capital=10_000,
        fee_bps=0,
        seed_bars=seed,
    )
    t0 = datetime(2025, 1, 2, tzinfo=timezone.utc)
    last = seed["close"].iloc[-1]
    for i in range(30):
        last = float(last) + 0.5
        trader.on_bar(_ev(t0 + timedelta(minutes=i), last, closed=True))
    pos = trader.broker.positions()
    assert "BTCUSDT" in pos
    assert pos["BTCUSDT"] > 0


def test_open_bar_only_updates_mark():
    seed = _seed(300)
    trader = LivePaperTrader(
        symbol="BTCUSDT",
        strategy=Momentum(fast=5, slow=20),
        warmup=100,
        capital=10_000,
        seed_bars=seed,
    )
    bars_before = len(trader._bars)
    trader.on_bar(_ev(datetime(2025, 2, 1, tzinfo=timezone.utc), 999.0, closed=False))
    assert len(trader._bars) == bars_before
