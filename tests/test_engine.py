import pandas as pd

from algotrade.backtest import BacktestEngine, CostModel
from algotrade.strategies import Momentum
from algotrade.strategies.base import Strategy


class AlwaysFlat(Strategy):
    name = "flat"

    def generate(self, bars):
        return pd.Series(0, index=bars.index, dtype=int)


class AlwaysLong(Strategy):
    name = "long"

    def generate(self, bars):
        return pd.Series(1, index=bars.index, dtype=int)


def test_flat_strategy_preserves_cash(trending_bars):
    engine = BacktestEngine(cost_model=CostModel(0, 0), initial_cash=10_000)
    r = engine.run(trending_bars, AlwaysFlat())
    assert abs(r.equity.iloc[-1] - 10_000) < 1e-6
    assert r.trades.empty
    assert r.metrics.total_return == 0.0


def test_always_long_tracks_buyhold(trending_bars):
    engine = BacktestEngine(cost_model=CostModel(0, 0), initial_cash=10_000)
    r = engine.run(trending_bars, AlwaysLong())
    first_open = trending_bars["open"].iloc[1]
    last_close = trending_bars["close"].iloc[-1]
    expected = 10_000 * last_close / first_open
    assert abs(r.equity.iloc[-1] - expected) / expected < 0.01


def test_momentum_profits_on_trend(trending_bars):
    engine = BacktestEngine(cost_model=CostModel(5, 2), initial_cash=10_000)
    r = engine.run(trending_bars, Momentum(fast=10, slow=30))
    assert r.metrics.total_return > 0
    assert r.metrics.num_trades >= 1
    assert r.metrics.total_fees > 0


def test_costs_reduce_returns(trending_bars):
    no_cost = BacktestEngine(cost_model=CostModel(0, 0), initial_cash=10_000).run(
        trending_bars, Momentum(fast=10, slow=30)
    )
    with_cost = BacktestEngine(cost_model=CostModel(50, 20), initial_cash=10_000).run(
        trending_bars, Momentum(fast=10, slow=30)
    )
    assert with_cost.metrics.total_return < no_cost.metrics.total_return
    assert with_cost.metrics.total_fees > 0
