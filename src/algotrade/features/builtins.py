from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from algotrade.features.base import Feature


@dataclass(repr=False)
class SMA(Feature):
    window: int = 20
    col: str = "close"

    def key(self) -> str:
        return f"sma_{self.col}_{self.window}"

    def compute(self, bars: pd.DataFrame) -> pd.Series:
        return bars[self.col].rolling(self.window).mean()


@dataclass(repr=False)
class EMA(Feature):
    span: int = 20
    col: str = "close"

    def key(self) -> str:
        return f"ema_{self.col}_{self.span}"

    def compute(self, bars: pd.DataFrame) -> pd.Series:
        return bars[self.col].ewm(span=self.span, adjust=False).mean()


@dataclass(repr=False)
class Return(Feature):
    n: int = 1
    col: str = "close"

    def key(self) -> str:
        return f"ret_{self.col}_{self.n}"

    def compute(self, bars: pd.DataFrame) -> pd.Series:
        return bars[self.col].pct_change(self.n)


@dataclass(repr=False)
class LogReturn(Feature):
    n: int = 1
    col: str = "close"

    def key(self) -> str:
        return f"logret_{self.col}_{self.n}"

    def compute(self, bars: pd.DataFrame) -> pd.Series:
        c = bars[self.col]
        return np.log(c / c.shift(self.n))


@dataclass(repr=False)
class ZScore(Feature):
    window: int = 20
    col: str = "close"

    def key(self) -> str:
        return f"z_{self.col}_{self.window}"

    def compute(self, bars: pd.DataFrame) -> pd.Series:
        s = bars[self.col]
        mu = s.rolling(self.window).mean()
        sd = s.rolling(self.window).std(ddof=0)
        return (s - mu) / sd.replace(0, np.nan)


@dataclass(repr=False)
class RSI(Feature):
    window: int = 14

    def key(self) -> str:
        return f"rsi_{self.window}"

    def compute(self, bars: pd.DataFrame) -> pd.Series:
        delta = bars["close"].diff()
        up = delta.clip(lower=0)
        down = -delta.clip(upper=0)
        roll_up = up.ewm(alpha=1 / self.window, adjust=False).mean()
        roll_down = down.ewm(alpha=1 / self.window, adjust=False).mean()
        rs = roll_up / roll_down.replace(0, np.nan)
        return 100 - 100 / (1 + rs)


@dataclass(repr=False)
class ATR(Feature):
    window: int = 14

    def key(self) -> str:
        return f"atr_{self.window}"

    def compute(self, bars: pd.DataFrame) -> pd.Series:
        high, low, close = bars["high"], bars["low"], bars["close"]
        prev_close = close.shift(1)
        tr = pd.concat(
            [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
        ).max(axis=1)
        return tr.ewm(alpha=1 / self.window, adjust=False).mean()


@dataclass(repr=False)
class BollingerBands(Feature):
    window: int = 20
    k: float = 2.0
    col: str = "close"

    def key(self) -> str:
        return f"bb_{self.col}_{self.window}_{self.k}"

    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        s = bars[self.col]
        mid = s.rolling(self.window).mean()
        sd = s.rolling(self.window).std(ddof=0)
        upper = mid + self.k * sd
        lower = mid - self.k * sd
        width = (upper - lower) / mid.replace(0, np.nan)
        pct_b = (s - lower) / (upper - lower).replace(0, np.nan)
        return pd.DataFrame({"upper": upper, "lower": lower, "mid": mid,
                             "width": width, "pct_b": pct_b}, index=bars.index)


@dataclass(repr=False)
class RealizedVol(Feature):
    window: int = 30
    periods_per_year: int = 252

    def key(self) -> str:
        return f"rvol_{self.window}"

    def compute(self, bars: pd.DataFrame) -> pd.Series:
        log_ret = np.log(bars["close"] / bars["close"].shift(1))
        return log_ret.rolling(self.window).std(ddof=0) * np.sqrt(self.periods_per_year)
