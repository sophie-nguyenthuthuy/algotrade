"""TimescaleBarStore tests — opt-in via ALGOTRADE_PG_DSN env."""

from __future__ import annotations

import os
from datetime import datetime, timezone

import pandas as pd
import pytest

DSN = os.environ.get("ALGOTRADE_PG_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="set ALGOTRADE_PG_DSN to run")


def _sample_bars(n=10):
    idx = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC")
    return pd.DataFrame({
        "ts": idx,
        "open": range(100, 100 + n),
        "high": range(101, 101 + n),
        "low": range(99, 99 + n),
        "close": range(100, 100 + n),
        "volume": [1000] * n,
    })


def test_upsert_and_load_roundtrip():
    from algotrade.data import TimescaleBarStore
    store = TimescaleBarStore(DSN)
    df = _sample_bars()
    n = store.upsert("test", "TESTSYM", "1d", df)
    assert n == len(df)
    loaded = store.load("TESTSYM", interval="1d", source="test")
    assert len(loaded) == len(df)
    assert loaded["close"].iloc[-1] == df["close"].iloc[-1]


def test_upsert_is_idempotent():
    from algotrade.data import TimescaleBarStore
    store = TimescaleBarStore(DSN)
    df = _sample_bars()
    store.upsert("test", "TESTSYM2", "1d", df)
    store.upsert("test", "TESTSYM2", "1d", df)  # same rows
    loaded = store.load("TESTSYM2", interval="1d", source="test")
    assert len(loaded) == len(df)


def test_symbols_listing():
    from algotrade.data import TimescaleBarStore
    store = TimescaleBarStore(DSN)
    store.upsert("test", "TESTSYM3", "1d", _sample_bars())
    syms = store.symbols()
    assert "TESTSYM3" in syms["symbol"].values
