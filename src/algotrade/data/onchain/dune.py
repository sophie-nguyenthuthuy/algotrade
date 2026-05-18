from __future__ import annotations

import os
import time
from typing import Any

import httpx
import pandas as pd

_BASE = "https://api.dune.com/api/v1"


class Dune:
    """Thin Dune Analytics client.

    Two patterns supported:
      • `query_result(qid)` — fetch the *latest* cached results for a saved query
        (instant, free-tier friendly).
      • `execute_and_wait(qid, params)` — kick off a fresh execution with optional
        query-parameter overrides and poll for completion. Costs credits.

    Reads DUNE_API_KEY from env. All methods raise if the key is missing.
    """

    def __init__(self, api_key: str | None = None, timeout: float = 30.0):
        self.api_key = api_key or os.environ.get("DUNE_API_KEY", "")
        self._client = httpx.Client(
            timeout=timeout,
            headers={"X-Dune-API-Key": self.api_key} if self.api_key else {},
        )

    def __del__(self):
        try:
            self._client.close()
        except Exception:
            pass

    def _require_key(self) -> None:
        if not self.api_key:
            raise RuntimeError("DUNE_API_KEY not set")

    def query_result(self, query_id: int) -> pd.DataFrame:
        self._require_key()
        r = self._client.get(f"{_BASE}/query/{query_id}/results")
        r.raise_for_status()
        rows = r.json().get("result", {}).get("rows", [])
        return pd.DataFrame(rows)

    def execute(self, query_id: int, params: dict[str, Any] | None = None) -> str:
        self._require_key()
        payload = {"query_parameters": params or {}}
        r = self._client.post(f"{_BASE}/query/{query_id}/execute", json=payload)
        r.raise_for_status()
        return r.json()["execution_id"]

    def status(self, execution_id: str) -> dict:
        self._require_key()
        r = self._client.get(f"{_BASE}/execution/{execution_id}/status")
        r.raise_for_status()
        return r.json()

    def execution_result(self, execution_id: str) -> pd.DataFrame:
        self._require_key()
        r = self._client.get(f"{_BASE}/execution/{execution_id}/results")
        r.raise_for_status()
        rows = r.json().get("result", {}).get("rows", [])
        return pd.DataFrame(rows)

    def execute_and_wait(
        self,
        query_id: int,
        params: dict[str, Any] | None = None,
        poll_secs: float = 2.0,
        timeout_secs: float = 300.0,
    ) -> pd.DataFrame:
        execution_id = self.execute(query_id, params)
        deadline = time.time() + timeout_secs
        terminal = {"QUERY_STATE_COMPLETED", "QUERY_STATE_FAILED",
                    "QUERY_STATE_CANCELLED", "QUERY_STATE_EXPIRED"}
        while time.time() < deadline:
            state = self.status(execution_id).get("state")
            if state in terminal:
                if state != "QUERY_STATE_COMPLETED":
                    raise RuntimeError(f"dune execution {execution_id} ended in {state}")
                return self.execution_result(execution_id)
            time.sleep(poll_secs)
        raise TimeoutError(f"dune execution {execution_id} timed out after {timeout_secs}s")
