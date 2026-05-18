from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def trending_bars() -> pd.DataFrame:
    n = 400
    idx = pd.date_range("2022-01-01", periods=n, freq="1D", tz="UTC")
    drift = np.linspace(0, 0.6, n)
    noise = np.random.RandomState(42).normal(0, 0.005, n)
    close = 100 * np.exp(np.cumsum(drift / n + noise))
    df = pd.DataFrame(
        {
            "ts": idx,
            "open": close,
            "high": close * 1.005,
            "low": close * 0.995,
            "close": close,
            "volume": np.full(n, 1_000_000.0),
        }
    )
    return df


@pytest.fixture
def trending_panel() -> dict:
    """Two correlated trending symbols for portfolio engine tests."""
    n = 400
    idx = pd.date_range("2022-01-01", periods=n, freq="1D", tz="UTC")
    rng = np.random.RandomState(7)
    drift = np.linspace(0, 0.6, n)
    out = {}
    for sym, sigma in (("AAA", 0.005), ("BBB", 0.008)):
        noise = rng.normal(0, sigma, n)
        close = 100 * np.exp(np.cumsum(drift / n + noise))
        out[sym] = pd.DataFrame({
            "ts": idx,
            "open": close, "high": close * 1.005, "low": close * 0.995,
            "close": close, "volume": np.full(n, 1_000_000.0),
        })
    return out


@pytest.fixture
def mean_reverting_bars() -> pd.DataFrame:
    rng = np.random.RandomState(0)
    n = 400
    idx = pd.date_range("2022-01-01", periods=n, freq="1D", tz="UTC")
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.6 * x[i - 1] + rng.normal(0, 1)
    close = 100 * np.exp(x * 0.02)
    df = pd.DataFrame(
        {
            "ts": idx,
            "open": close,
            "high": close * 1.005,
            "low": close * 0.995,
            "close": close,
            "volume": np.full(n, 1_000_000.0),
        }
    )
    return df
