import pandas as pd

from algotrade.backtest import CostModel, PortfolioBacktestEngine
from algotrade.portfolio import (
    DrawdownBreaker,
    EqualWeight,
    PortfolioStrategy,
    PositionCap,
    RiskStack,
    VolTarget,
)
from algotrade.strategies import Momentum
from algotrade.strategies.base import Strategy


class AlwaysLong(Strategy):
    name = "long"

    def generate(self, bars):
        return pd.Series(1, index=bars.index, dtype=int)


class AlwaysFlat(Strategy):
    name = "flat"

    def generate(self, bars):
        return pd.Series(0, index=bars.index, dtype=int)


def test_flat_portfolio_preserves_cash(trending_panel):
    pf = PortfolioStrategy(legs={s: AlwaysFlat() for s in trending_panel})
    engine = PortfolioBacktestEngine(cost_model=CostModel(0, 0), initial_cash=10_000)
    r = engine.run(trending_panel, pf)
    assert abs(r.equity.iloc[-1] - 10_000) < 1e-6
    assert r.trades.empty


def test_equal_weight_long_both_profits(trending_panel):
    pf = PortfolioStrategy(legs={s: AlwaysLong() for s in trending_panel})
    engine = PortfolioBacktestEngine(
        cost_model=CostModel(0, 0), initial_cash=10_000, allocator=EqualWeight()
    )
    r = engine.run(trending_panel, pf)
    assert r.metrics.total_return > 0
    # weights should be ~0.5 per symbol once allocated
    active_rows = r.weights[(r.weights.abs().sum(axis=1) > 0)]
    assert (active_rows.abs() <= 0.55).all().all()


def test_position_cap_clips(trending_panel):
    pf = PortfolioStrategy(legs={s: AlwaysLong() for s in trending_panel})
    risk = RiskStack(guards=[PositionCap(0.25)])
    engine = PortfolioBacktestEngine(
        cost_model=CostModel(0, 0), initial_cash=10_000,
        allocator=EqualWeight(), risk=risk,
    )
    r = engine.run(trending_panel, pf)
    active = r.weights[(r.weights.abs().sum(axis=1) > 0)]
    assert (active.abs() <= 0.255).all().all()


def test_dd_breaker_flattens_and_stays_flat(trending_panel):
    panel = {s: df.copy() for s, df in trending_panel.items()}
    half = len(next(iter(panel.values()))) // 2
    for df in panel.values():
        df.loc[df.index[half:], ["open", "high", "low", "close"]] *= 0.5

    pf = PortfolioStrategy(legs={s: AlwaysLong() for s in panel})
    risk = RiskStack(guards=[DrawdownBreaker(max_drawdown=0.10, cooldown_bars=5)])
    engine = PortfolioBacktestEngine(
        cost_model=CostModel(0, 0), initial_cash=10_000,
        allocator=EqualWeight(), risk=risk,
    )
    r = engine.run(panel, pf)
    tail = r.weights.tail(20)
    assert (tail.abs().sum(axis=1) < 1e-10).any()


def test_voltarget_gives_lower_weight_to_higher_vol(trending_panel):
    pf = PortfolioStrategy(legs={s: AlwaysLong() for s in trending_panel})
    engine = PortfolioBacktestEngine(
        cost_model=CostModel(0, 0), initial_cash=10_000,
        allocator=VolTarget(target_annual_vol=0.15, lookback=60, max_leg_weight=0.9),
    )
    r = engine.run(trending_panel, pf)
    last = r.weights.tail(30).abs().mean()
    assert last["AAA"] > last["BBB"]  # AAA has lower vol → bigger weight


def test_portfolio_with_momentum_runs(trending_panel):
    pf = PortfolioStrategy(legs={
        s: Momentum(fast=10, slow=30) for s in trending_panel
    })
    engine = PortfolioBacktestEngine(
        cost_model=CostModel(5, 2), initial_cash=10_000,
    )
    r = engine.run(trending_panel, pf)
    assert r.metrics.num_trades >= 0
    assert r.metrics.total_fees >= 0
