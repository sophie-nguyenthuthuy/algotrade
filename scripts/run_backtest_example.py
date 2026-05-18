"""End-to-end example: fetch → backtest → print metrics.

Usage:
    python scripts/run_backtest_example.py
"""

from __future__ import annotations

from datetime import datetime, timezone

from algotrade.backtest import BacktestEngine, CostModel
from algotrade.data import BarStore, YahooSource
from algotrade.strategies import Momentum


def main() -> None:
    src = YahooSource()
    store = BarStore()
    symbol = "BTC-USD"
    interval = "1d"
    start = datetime(2022, 1, 1, tzinfo=timezone.utc)

    df = src.fetch(symbol, start=start, interval=interval)
    store.upsert("yahoo", symbol, interval, df)

    bars = store.load(symbol, interval=interval, source="yahoo")
    engine = BacktestEngine(cost_model=CostModel(fee_bps=10, slippage_bps=5), initial_cash=10_000)
    result = engine.run(bars, Momentum(fast=20, slow=50))

    print(f"\n{symbol} momentum(20/50) — {len(bars)} bars")
    print(result.summary())


if __name__ == "__main__":
    main()
