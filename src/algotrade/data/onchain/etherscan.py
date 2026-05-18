from __future__ import annotations

import os

import httpx
import pandas as pd

_BASE = "https://api.etherscan.io/v2/api"
_DEFAULT_CHAIN_ID = 1  # Ethereum mainnet


class Etherscan:
    """Thin client for Etherscan V2 multichain endpoints.

    Reads ETHERSCAN_API_KEY from env; an API key is required for V2 (the
    legacy free tier is gone). Sign up at etherscan.io for a free key.
    """

    def __init__(
        self,
        api_key: str | None = None,
        chain_id: int = _DEFAULT_CHAIN_ID,
        timeout: float = 20.0,
    ):
        self.api_key = api_key or os.environ.get("ETHERSCAN_API_KEY", "")
        self.chain_id = chain_id
        self._client = httpx.Client(timeout=timeout)

    def __del__(self):
        try:
            self._client.close()
        except Exception:
            pass

    def _get(self, module: str, action: str, **params) -> dict:
        if not self.api_key:
            raise RuntimeError("ETHERSCAN_API_KEY not set — required for V2 API")
        params = {
            "chainid": self.chain_id,
            "module": module,
            "action": action,
            "apikey": self.api_key,
            **params,
        }
        r = self._client.get(_BASE, params=params)
        r.raise_for_status()
        body = r.json()
        if str(body.get("status", "1")) == "0" and body.get("message") not in {"OK", "No transactions found"}:
            raise RuntimeError(f"etherscan error: {body.get('result') or body.get('message')}")
        return body

    def gas_oracle(self) -> dict:
        return self._get("gastracker", "gasoracle")["result"]

    def eth_supply(self) -> float:
        return float(self._get("stats", "ethsupply")["result"]) / 1e18

    def eth_price(self) -> dict:
        return self._get("stats", "ethprice")["result"]

    def block_no(self) -> int:
        return int(self._get("proxy", "eth_blockNumber")["result"], 16)

    def address_balance(self, address: str) -> float:
        wei = int(self._get("account", "balance", address=address, tag="latest")["result"])
        return wei / 1e18

    def normal_tx(self, address: str, startblock: int = 0, endblock: int = 99_999_999) -> pd.DataFrame:
        body = self._get(
            "account", "txlist",
            address=address, startblock=startblock, endblock=endblock,
            sort="asc",
        )
        rows = body.get("result", [])
        if not isinstance(rows, list) or not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df["ts"] = pd.to_datetime(df["timeStamp"].astype(int), unit="s", utc=True)
        df["value_eth"] = df["value"].astype(float) / 1e18
        return df[["ts", "hash", "from", "to", "value_eth", "gasUsed", "gasPrice", "isError"]]
