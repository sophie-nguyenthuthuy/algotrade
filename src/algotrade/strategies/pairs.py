from __future__ import annotations

import numpy as np
import pandas as pd

from algotrade.strategies.base import Strategy


class PairsTrading(Strategy):
    """Pair spread z-score reversion.

    Requires bars with columns close_a, close_b. The single-symbol backtest
    engine doesn't drive this directly — use it via PairsRunner (TODO) or
    feed a synthetic 'close' = log(a) - beta*log(b) and `close_a`,`close_b`.
    """

    name = "pairs"

    def __init__(self, lookback: int = 60, entry_z: float = 2.0, exit_z: float = 0.5):
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z

    def generate(self, bars: pd.DataFrame) -> pd.Series:
        if {"close_a", "close_b"}.issubset(bars.columns):
            spread = np.log(bars["close_a"]) - np.log(bars["close_b"])
        else:
            spread = bars["close"]

        mu = spread.rolling(self.lookback).mean()
        sd = spread.rolling(self.lookback).std(ddof=0)
        z = (spread - mu) / sd.replace(0, np.nan)

        sig = pd.Series(0, index=spread.index, dtype=int)
        pos = 0
        for i, zi in enumerate(z.to_numpy()):
            if np.isnan(zi):
                sig.iat[i] = 0
                continue
            if pos == 0:
                if zi >= self.entry_z:
                    pos = -1
                elif zi <= -self.entry_z:
                    pos = 1
            elif pos == 1 and zi >= -self.exit_z:
                pos = 0
            elif pos == -1 and zi <= self.exit_z:
                pos = 0
            sig.iat[i] = pos
        return sig.rename("signal")
