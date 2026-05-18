import pandas as pd
import pytest

from algotrade.backtest import CostModel, WalkForwardEngine
from algotrade.features import RSI, SMA, CachedFeatureSet
from algotrade.strategies import RSIMomentum


def test_cache_fits_and_returns_full(trending_bars):
    cache = CachedFeatureSet(features=[SMA(20), SMA(50), RSI(14)])
    cache.fit(trending_bars)
    df = cache.full()
    assert set(["sma_close_20", "sma_close_50", "rsi_14"]) <= set(df.columns)
    assert len(df) == len(trending_bars)


def test_cache_slice_matches_iloc(trending_bars):
    cache = CachedFeatureSet(features=[SMA(20)]).fit(trending_bars)
    sliced = cache.slice(50, 100)
    expected = cache.full().iloc[50:100]
    pd.testing.assert_frame_equal(sliced, expected)


def test_cache_refits_on_data_change(trending_bars):
    cache = CachedFeatureSet(features=[SMA(20)])
    cache.fit(trending_bars)
    first_hash = cache._bars_hash

    modified = trending_bars.copy()
    modified.loc[modified.index[100:200], "close"] *= 1.5
    cache.fit(modified)
    assert cache._bars_hash != first_hash


def test_cache_is_idempotent_on_same_data(trending_bars):
    cache = CachedFeatureSet(features=[SMA(20)])
    cache.fit(trending_bars)
    h1 = cache._bars_hash
    cache.fit(trending_bars)
    h2 = cache._bars_hash
    assert h1 == h2


def test_walkforward_with_cache_runs(trending_bars):
    """Cached features should produce a valid OOS curve with at least as
    much trading activity as uncached (warm-up bars carry real history
    instead of resetting to NaN at each fold boundary)."""
    cache = CachedFeatureSet(features=[SMA(20), SMA(50), RSI(14)])
    no_cache = WalkForwardEngine(
        train_bars=120, test_bars=60, strategy_cls=RSIMomentum,
        cost_model=CostModel(0, 0),
    ).run(trending_bars)
    with_cache = WalkForwardEngine(
        train_bars=120, test_bars=60, strategy_cls=RSIMomentum,
        cost_model=CostModel(0, 0), feature_cache=cache,
    ).run(trending_bars)
    assert len(with_cache.folds) == len(no_cache.folds)
    assert with_cache.equity.iloc[-1] > 0
    # cached uses real history at fold start → at least as many trades
    assert with_cache.metrics.num_trades >= no_cache.metrics.num_trades


def test_rsi_momentum_strategy_basic(trending_bars):
    strat = RSIMomentum(fast=10, slow=30, rsi_window=14)
    sig = strat.generate(trending_bars)
    assert set(sig.unique()) <= {0, 1}
    assert sig.iloc[-1] == 1  # bull trend at end
    with pytest.raises(ValueError):
        RSIMomentum(fast=30, slow=10)
