from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


class Feature(ABC):
    """Stateless transform: bars → 1-d Series or n-d DataFrame.

    Implementations must be deterministic and use only past data (no
    look-ahead). The `key()` is a stable name used to identify the feature
    in a FeatureSet and to cache results across walk-forward folds.
    """

    @abstractmethod
    def key(self) -> str:
        ...

    @abstractmethod
    def compute(self, bars: pd.DataFrame) -> pd.Series | pd.DataFrame:
        ...

    def __repr__(self) -> str:
        return self.key()


@dataclass
class FeatureSet:
    """Compose features. `compute(bars)` returns a DataFrame keyed by feature."""

    features: list[Feature]

    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        out: dict[str, pd.Series] = {}
        for f in self.features:
            res = f.compute(bars)
            if isinstance(res, pd.DataFrame):
                for col in res.columns:
                    out[f"{f.key()}.{col}"] = res[col]
            else:
                out[f.key()] = res
        df = pd.DataFrame(out)
        df.index = pd.DatetimeIndex(bars["ts"].to_numpy())
        return df
