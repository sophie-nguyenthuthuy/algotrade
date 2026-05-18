import pytest

from algotrade.strategies import (
    DonchianBreakout,
    MeanReversion,
    Momentum,
    list_strategies,
)


def test_registry_lists_all():
    names = list_strategies()
    assert {"momentum", "mean_reversion", "breakout", "pairs"} <= set(names)


def test_momentum_signal_bounds(trending_bars):
    sig = Momentum(fast=10, slow=30).generate(trending_bars)
    assert set(sig.unique()) <= {-1, 0, 1}
    assert sig.iloc[-1] == 1


def test_momentum_invalid_params():
    with pytest.raises(ValueError):
        Momentum(fast=50, slow=20)


def test_mean_reversion_signal_bounds(mean_reverting_bars):
    sig = MeanReversion().generate(mean_reverting_bars)
    assert set(sig.unique()) <= {-1, 0, 1}
    assert (sig != 0).sum() > 0


def test_breakout_signal_bounds(trending_bars):
    sig = DonchianBreakout(entry=20, exit=10).generate(trending_bars)
    assert set(sig.unique()) <= {0, 1}
    assert (sig == 1).sum() > 0


def test_breakout_invalid_params():
    with pytest.raises(ValueError):
        DonchianBreakout(entry=10, exit=20)
