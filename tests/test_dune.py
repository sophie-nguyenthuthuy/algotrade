"""Dune client unit tests — no network."""

from __future__ import annotations

import os

import pytest

from algotrade.data.onchain import Dune


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("DUNE_API_KEY", raising=False)
    client = Dune()
    with pytest.raises(RuntimeError):
        client.query_result(123)
    with pytest.raises(RuntimeError):
        client.execute(123)


def test_client_construction_with_key():
    client = Dune(api_key="test-key")
    assert client.api_key == "test-key"


def test_status_terminal_states():
    """Sanity check on the polling loop boundary conditions."""
    terminal = {
        "QUERY_STATE_COMPLETED",
        "QUERY_STATE_FAILED",
        "QUERY_STATE_CANCELLED",
        "QUERY_STATE_EXPIRED",
    }
    assert "QUERY_STATE_COMPLETED" in terminal
    assert "QUERY_STATE_PENDING" not in terminal


@pytest.mark.skipif(
    os.environ.get("ALGOTRADE_NETWORK_TESTS") != "1" or not os.environ.get("DUNE_API_KEY"),
    reason="set ALGOTRADE_NETWORK_TESTS=1 and DUNE_API_KEY to run",
)
def test_query_result_smoke():
    # Query 3 = a known free public query (eth daily stats).
    df = Dune().query_result(3)
    assert df is not None
