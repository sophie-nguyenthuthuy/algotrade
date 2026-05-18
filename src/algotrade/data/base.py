from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

import pandas as pd


@dataclass(frozen=True, slots=True)
class Bar:
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


BAR_COLUMNS = ["ts", "open", "high", "low", "close", "volume"]


class DataSource(ABC):
    name: str

    @abstractmethod
    def fetch(
        self,
        symbol: str,
        start: datetime,
        end: datetime | None = None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """Return a DataFrame with columns: ts, open, high, low, close, volume."""

    @staticmethod
    def _normalize(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        missing = [c for c in BAR_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"data source returned df missing columns: {missing}")
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df[BAR_COLUMNS].sort_values("ts").reset_index(drop=True)
        df = df.drop_duplicates(subset=["ts"], keep="last")
        return df
