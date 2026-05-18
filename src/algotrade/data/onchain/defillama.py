from __future__ import annotations

import httpx
import pandas as pd

_BASE = "https://api.llama.fi"
_COINS = "https://coins.llama.fi"


class DefiLlama:
    """Public, key-free on-chain endpoints from DefiLlama.

    Covers two useful surfaces:
      • protocol TVL (token-incentive aware, broken out by chain)
      • token prices (across chains; supports historical bulk queries)

    Returned frames are wide enough to merge directly onto OHLCV bars.
    """

    def __init__(self, timeout: float = 30.0):
        self._client = httpx.Client(timeout=timeout)

    def __del__(self):
        try:
            self._client.close()
        except Exception:
            pass

    def protocols(self) -> pd.DataFrame:
        r = self._client.get(f"{_BASE}/protocols")
        r.raise_for_status()
        return pd.DataFrame(r.json())

    def protocol_tvl(self, slug: str) -> pd.DataFrame:
        """Daily TVL history for a single protocol (e.g. 'uniswap', 'aave')."""
        r = self._client.get(f"{_BASE}/protocol/{slug}")
        r.raise_for_status()
        data = r.json()
        tvl = data.get("tvl", [])
        if not tvl:
            return pd.DataFrame(columns=["ts", "tvl_usd"])
        df = pd.DataFrame(tvl)
        df["ts"] = pd.to_datetime(df["date"], unit="s", utc=True)
        return df.rename(columns={"totalLiquidityUSD": "tvl_usd"})[["ts", "tvl_usd"]]

    def chain_tvl(self, chain: str = "Ethereum") -> pd.DataFrame:
        r = self._client.get(f"{_BASE}/v2/historicalChainTvl/{chain}")
        r.raise_for_status()
        df = pd.DataFrame(r.json())
        df["ts"] = pd.to_datetime(df["date"], unit="s", utc=True)
        return df.rename(columns={"tvl": "tvl_usd"})[["ts", "tvl_usd"]]

    def current_price(self, coins: list[str]) -> pd.DataFrame:
        """`coins` like ['coingecko:bitcoin', 'ethereum:0x...']."""
        key = ",".join(coins)
        r = self._client.get(f"{_COINS}/prices/current/{key}")
        r.raise_for_status()
        rows = [
            {"coin": k, **v} for k, v in r.json().get("coins", {}).items()
        ]
        return pd.DataFrame(rows)
