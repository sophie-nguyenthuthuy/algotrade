from __future__ import annotations

import pandas as pd

from algotrade.features import RSI, SMA, FeatureSet
from algotrade.strategies.base import Strategy


class RSIMomentum(Strategy):
    """Long when fast SMA > slow SMA AND RSI > 50.

    Demonstrates feature-cache integration: if `attach_features(df)` is
    called before `generate`, those precomputed columns are used directly
    instead of recomputing — a 10–50x speedup inside walk-forward loops.
    """

    name = "rsi_momentum"

    def __init__(self, fast: int = 20, slow: int = 50, rsi_window: int = 14):
        if fast >= slow:
            raise ValueError("fast must be < slow")
        self.fast = fast
        self.slow = slow
        self.rsi_window = rsi_window
        self._features: pd.DataFrame | None = None

    def attach_features(self, features: pd.DataFrame) -> None:
        self._features = features

    def generate(self, bars: pd.DataFrame) -> pd.Series:
        if self._features is not None and self._features.shape[0] == len(bars):
            df = self._features
            fast_key = f"sma_close_{self.fast}"
            slow_key = f"sma_close_{self.slow}"
            rsi_key = f"rsi_{self.rsi_window}"
            if {fast_key, slow_key, rsi_key} <= set(df.columns):
                fast_sma = df[fast_key].to_numpy()
                slow_sma = df[slow_key].to_numpy()
                rsi = df[rsi_key].to_numpy()
            else:
                fast_sma, slow_sma, rsi = self._compute(bars)
        else:
            fast_sma, slow_sma, rsi = self._compute(bars)

        sig = (fast_sma > slow_sma) & (rsi > 50)
        out = pd.Series(sig.astype(int), index=bars.index, name="signal")
        return out

    def _compute(self, bars: pd.DataFrame):
        fs = FeatureSet([
            SMA(window=self.fast), SMA(window=self.slow), RSI(window=self.rsi_window),
        ])
        df = fs.compute(bars)
        return (
            df[f"sma_close_{self.fast}"].to_numpy(),
            df[f"sma_close_{self.slow}"].to_numpy(),
            df[f"rsi_{self.rsi_window}"].to_numpy(),
        )
