import numpy as np
import pandas as pd

from algotrade.backtest.metrics import compute_metrics


def test_flat_equity_zero_metrics():
    idx = pd.date_range("2024-01-01", periods=252, freq="1D", tz="UTC")
    equity = pd.Series(np.ones(252) * 100, index=idx)
    m = compute_metrics(equity, pd.DataFrame())
    assert m.total_return == 0.0
    assert m.cagr == 0.0
    assert m.sharpe == 0.0
    assert m.max_drawdown == 0.0


def test_monotone_growth_positive_metrics():
    idx = pd.date_range("2024-01-01", periods=252, freq="1D", tz="UTC")
    equity = pd.Series(100 * np.cumprod(1 + np.full(252, 0.001)), index=idx)
    m = compute_metrics(equity, pd.DataFrame())
    assert m.total_return > 0
    assert m.cagr > 0
    assert m.sharpe > 0
    assert m.max_drawdown == 0.0


def test_drawdown_detected():
    idx = pd.date_range("2024-01-01", periods=10, freq="1D", tz="UTC")
    equity = pd.Series([100, 110, 120, 90, 95, 105, 100, 110, 115, 120], index=idx, dtype=float)
    m = compute_metrics(equity, pd.DataFrame())
    assert m.max_drawdown < 0
    assert abs(m.max_drawdown - (90 / 120 - 1)) < 1e-9


def test_win_rate_and_profit_factor():
    trades = pd.DataFrame({"pnl": [10, -5, 20, -10, 15]})
    idx = pd.date_range("2024-01-01", periods=2, freq="1D", tz="UTC")
    equity = pd.Series([100, 130], index=idx)
    m = compute_metrics(equity, trades)
    assert m.num_trades == 5
    assert m.win_rate == 0.6
    assert abs(m.profit_factor - (45 / 15)) < 1e-9
