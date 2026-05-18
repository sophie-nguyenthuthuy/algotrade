"""Alpaca broker tests — credentials-gated. Pure import smoke when no key."""

from __future__ import annotations

import os

import pytest


def test_missing_keys_raise(monkeypatch):
    from algotrade.execution.alpaca import AlpacaBroker
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_API_SECRET", raising=False)
    with pytest.raises(RuntimeError):
        AlpacaBroker()


def test_lazy_factory_only_imports_on_call():
    from algotrade.execution import get_alpaca  # should not raise
    with pytest.raises(RuntimeError):
        # no creds → broker constructor raises, NOT the import
        get_alpaca(api_key="", api_secret="")


@pytest.mark.skipif(
    os.environ.get("ALGOTRADE_NETWORK_TESTS") != "1"
    or not (os.environ.get("ALPACA_API_KEY") and os.environ.get("ALPACA_API_SECRET")),
    reason="set ALGOTRADE_NETWORK_TESTS=1 + ALPACA_API_KEY/SECRET to run",
)
def test_account_paper():
    from algotrade.execution import get_alpaca
    broker = get_alpaca(paper=True)
    acct = broker.account()
    assert acct["paper"] is True
    assert "equity" in acct
    assert "buying_power" in acct
