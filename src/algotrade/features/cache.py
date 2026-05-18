from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd

from algotrade.features.base import Feature, FeatureSet


def _hash_bars(bars: pd.DataFrame) -> str:
    """Stable hash over the bar data so we can detect mutation."""
    parts = [
        str(len(bars)),
        str(bars["ts"].iloc[0]) if not bars.empty else "",
        str(bars["ts"].iloc[-1]) if not bars.empty else "",
        str(bars[["open", "high", "low", "close", "volume"]].sum().to_numpy()),
    ]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


@dataclass
class CachedFeatureSet:
    """Computes features once per (bars-identity × feature-key) and slices.

    Designed for walk-forward / purged-CV where the same underlying bars are
    re-sliced into many train/test windows. We compute features on the *full*
    panel once, then `slice(start, end)` returns the relevant view in O(1).

    A second `slice_by_index(idx)` lets external splitters pass an arbitrary
    iloc-style index array (used by PurgedKFold).
    """

    features: list[Feature]
    _cache: dict[str, pd.DataFrame] | None = None
    _bars_hash: str | None = None

    def fit(self, bars: pd.DataFrame) -> CachedFeatureSet:
        h = _hash_bars(bars)
        if h == self._bars_hash and self._cache is not None:
            return self
        fs = FeatureSet(features=self.features)
        df = fs.compute(bars)
        self._cache = {"full": df}
        self._bars_hash = h
        return self

    def full(self) -> pd.DataFrame:
        if self._cache is None:
            raise RuntimeError("CachedFeatureSet not fit yet — call .fit(bars)")
        return self._cache["full"]

    def slice(self, start: int, end: int) -> pd.DataFrame:
        return self.full().iloc[start:end].copy()

    def slice_by_index(self, idx) -> pd.DataFrame:
        return self.full().iloc[idx].copy()

    def feature_keys(self) -> list[str]:
        return list(self.full().columns)
