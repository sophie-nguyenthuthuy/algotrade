import pytest

from algotrade.backtest import CostModel, WalkForwardEngine
from algotrade.strategies import Momentum


def test_walkforward_basic(trending_bars):
    engine = WalkForwardEngine(
        train_bars=100, test_bars=50,
        strategy_cls=Momentum,
        cost_model=CostModel(0, 0),
        initial_cash=10_000,
    )
    result = engine.run(trending_bars)
    assert len(result.folds) >= 2
    assert not result.folds_df.empty
    assert result.equity.is_monotonic_increasing or result.metrics.total_return != 0
    for f in result.folds:
        assert f.test_start > f.train_end or f.test_start == f.train_end


def test_walkforward_grid_search(trending_bars):
    engine = WalkForwardEngine(
        train_bars=120, test_bars=60,
        strategy_cls=Momentum,
        param_grid={"fast": [5, 10, 20], "slow": [30, 60]},
        cost_model=CostModel(0, 0),
        initial_cash=10_000,
    )
    result = engine.run(trending_bars)
    assert len(result.folds) >= 1
    for f in result.folds:
        assert "fast" in f.params
        assert "slow" in f.params
        assert f.params["fast"] < f.params["slow"]


def test_walkforward_invalid_windows():
    with pytest.raises(ValueError):
        WalkForwardEngine(train_bars=10, test_bars=50, strategy_cls=Momentum)
    with pytest.raises(ValueError):
        WalkForwardEngine(train_bars=100, test_bars=5, strategy_cls=Momentum)


def test_walkforward_anchored_vs_rolling(trending_bars):
    rolling = WalkForwardEngine(
        train_bars=100, test_bars=50, strategy_cls=Momentum,
        cost_model=CostModel(0, 0), anchored=False,
    ).run(trending_bars)
    anchored = WalkForwardEngine(
        train_bars=100, test_bars=50, strategy_cls=Momentum,
        cost_model=CostModel(0, 0), anchored=True,
    ).run(trending_bars)
    assert len(rolling.folds) == len(anchored.folds)
