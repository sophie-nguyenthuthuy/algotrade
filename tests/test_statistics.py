import numpy as np
import pandas as pd

from algotrade.backtest import (
    bootstrap_sharpe_ci,
    deflated_sharpe,
    sharpe,
    whites_reality_check,
)


def test_sharpe_zero_for_constant_returns():
    r = pd.Series([0.001] * 252)
    assert sharpe(r) == 0.0


def test_sharpe_positive_for_drift():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, 1000))
    s = sharpe(r)
    assert 0.5 < s < 3.0


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.001, 0.01, 1000))
    ci = bootstrap_sharpe_ci(r, n_resamples=400, seed=1)
    assert ci.lo < ci.point < ci.hi
    assert ci.hi - ci.lo > 0


def test_bootstrap_ci_wider_for_shorter_series():
    rng = np.random.default_rng(2)
    short = pd.Series(rng.normal(0.001, 0.01, 100))
    long = pd.Series(rng.normal(0.001, 0.01, 1000))
    ci_short = bootstrap_sharpe_ci(short, n_resamples=400, seed=2)
    ci_long = bootstrap_sharpe_ci(long, n_resamples=400, seed=2)
    assert (ci_short.hi - ci_short.lo) > (ci_long.hi - ci_long.lo)


def test_deflated_sharpe_increases_with_better_sr():
    a = deflated_sharpe(1.0, n_trials=10, n_observations=500)
    b = deflated_sharpe(2.0, n_trials=10, n_observations=500)
    assert b > a


def test_deflated_sharpe_decreases_with_more_trials():
    a = deflated_sharpe(1.5, n_trials=5, n_observations=500)
    b = deflated_sharpe(1.5, n_trials=500, n_observations=500)
    assert a > b  # more trials → harder to be significant


def test_whites_rc_rejects_h0_for_clear_alpha():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.002, 0.01, 500))  # 20 bps daily edge
    res = whites_reality_check(r, benchmark_returns=0.0, n_bootstrap=400, seed=3)
    assert res.p_value < 0.05


def test_whites_rc_fails_to_reject_for_zero_alpha():
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(0.0, 0.01, 500))
    res = whites_reality_check(r, benchmark_returns=0.0, n_bootstrap=400, seed=4)
    assert res.p_value > 0.05


def test_whites_rc_aligned_benchmark_required():
    import pytest
    s = pd.Series([0.01] * 100)
    b = pd.Series([0.0] * 50)
    with pytest.raises(ValueError):
        whites_reality_check(s, b)
