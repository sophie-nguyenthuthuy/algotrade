from __future__ import annotations

from abc import ABC, abstractmethod
from enum import IntEnum

import pandas as pd


class Signal(IntEnum):
    SHORT = -1
    FLAT = 0
    LONG = 1


class Strategy(ABC):
    """Stateless vectorized strategy.

    `generate(prices)` returns a Series of target positions in {-1, 0, 1}
    aligned to the input index. The backtest engine applies these one bar
    forward (signal at t executes at t+1 open) to avoid lookahead.
    """

    name: str = "strategy"

    @abstractmethod
    def generate(self, bars: pd.DataFrame) -> pd.Series:
        ...

    def __repr__(self) -> str:
        params = ",".join(f"{k}={v}" for k, v in self.__dict__.items())
        return f"{self.__class__.__name__}({params})"
