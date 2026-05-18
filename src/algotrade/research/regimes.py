from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import pandas as pd


class Regime(IntEnum):
    BEAR_LOW_VOL = 0
    BEAR_HIGH_VOL = 1
    BULL_LOW_VOL = 2
    BULL_HIGH_VOL = 3


_REGIME_LABELS = {
    Regime.BEAR_LOW_VOL: "bear/calm",
    Regime.BEAR_HIGH_VOL: "bear/storm",
    Regime.BULL_LOW_VOL: "bull/calm",
    Regime.BULL_HIGH_VOL: "bull/storm",
}


@dataclass
class RegimeReport:
    labels: pd.Series
    trend: pd.Series
    vol: pd.Series
    summary: pd.DataFrame

    def describe(self) -> str:
        return self.summary.to_string()


class RegimeDetector:
    """Simple 2-axis regime classifier.

    Axis 1 (trend): close vs slow SMA → bull (>) or bear (≤).
    Axis 2 (vol):   rolling realized vol vs its `vol_quantile` over the
                    same window → high vol (≥ quantile) or low vol.

    The four resulting regimes are deterministic, robust, and cheap to
    compute — good enough to gate or weight strategies on, and easy to
    explain to a risk reviewer. Swap in an HMM later if needed.
    """

    def __init__(
        self,
        trend_window: int = 100,
        vol_window: int = 30,
        vol_quantile: float = 0.66,
    ):
        if not 0 < vol_quantile < 1:
            raise ValueError("vol_quantile must be in (0, 1)")
        self.trend_window = trend_window
        self.vol_window = vol_window
        self.vol_quantile = vol_quantile

    def _features(self, bars: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        close = bars["close"]
        sma = close.rolling(self.trend_window).mean()
        trend = close > sma
        log_ret = np.log(close / close.shift(1))
        vol = log_ret.rolling(self.vol_window).std() * np.sqrt(252)
        return trend, vol

    def label(self, bars: pd.DataFrame) -> pd.Series:
        trend, vol = self._features(bars)
        vol_threshold = vol.expanding(min_periods=self.vol_window * 2).quantile(self.vol_quantile)
        high_vol = vol >= vol_threshold

        labels = pd.Series(np.nan, index=bars.index, name="regime")
        for r, (t, hv) in {
            Regime.BEAR_LOW_VOL: (False, False),
            Regime.BEAR_HIGH_VOL: (False, True),
            Regime.BULL_LOW_VOL: (True, False),
            Regime.BULL_HIGH_VOL: (True, True),
        }.items():
            mask = (trend == t) & (high_vol == hv)
            labels[mask] = int(r)
        return labels

    def report(self, bars: pd.DataFrame) -> RegimeReport:
        bars = bars.sort_values("ts").reset_index(drop=True).copy()
        bars.index = pd.DatetimeIndex(bars["ts"])
        trend, vol = self._features(bars)
        labels = self.label(bars)
        labels.index = bars.index

        log_ret = np.log(bars["close"] / bars["close"].shift(1)).dropna()
        df = pd.DataFrame({"ret": log_ret, "regime": labels.reindex(log_ret.index)})
        df = df.dropna()
        summary = (
            df.groupby("regime")["ret"]
            .agg(["count", "mean", "std", "min", "max"])
            .rename(columns={"count": "bars", "mean": "avg_ret", "std": "vol"})
        )
        summary["sharpe"] = summary["avg_ret"] / summary["vol"] * np.sqrt(252)
        summary["share"] = summary["bars"] / summary["bars"].sum()
        summary.index = summary.index.map(lambda i: _REGIME_LABELS.get(Regime(int(i)), str(i)))
        return RegimeReport(labels=labels, trend=trend.reindex(bars.index), vol=vol.reindex(bars.index), summary=summary)
