"""On-chain client tests — network-gated, opt-in via ALGOTRADE_NETWORK_TESTS=1."""

from __future__ import annotations

import os

import pytest

NETWORK = os.environ.get("ALGOTRADE_NETWORK_TESTS") == "1"
pytestmark = pytest.mark.skipif(not NETWORK, reason="set ALGOTRADE_NETWORK_TESTS=1 to run")


def test_defillama_chain_tvl_eth():
    from algotrade.data.onchain import DefiLlama
    df = DefiLlama().chain_tvl("Ethereum")
    assert not df.empty
    assert {"ts", "tvl_usd"}.issubset(df.columns)
    assert df["tvl_usd"].iloc[-1] > 0


def test_defillama_protocol_tvl_uniswap():
    from algotrade.data.onchain import DefiLlama
    df = DefiLlama().protocol_tvl("uniswap")
    assert not df.empty
    assert df["tvl_usd"].iloc[-1] > 0


def test_etherscan_gas_oracle():
    from algotrade.data.onchain import Etherscan
    gas = Etherscan().gas_oracle()
    assert "ProposeGasPrice" in gas
