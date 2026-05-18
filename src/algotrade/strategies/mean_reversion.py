from __future__ import annotations

import numpy as np
import pandas as pd

from algotrade.strategies.base import Strategy


class MeanReversion(Strategy):
    name = "mean_reversion"

    def __init__(self, lookback: int = 20, entry_z: float = 1.5, exit_z: float = 0.25):
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z

    def generate(self, bars: pd.DataFrame) -> pd.Series:
        close = bars["close"]
        mu = close.rolling(self.lookback).mean()
        sd = close.rolling(self.lookback).std(ddof=0)
        z = (close - mu) / sd.replace(0, np.nan)

        sig = pd.Series(0, index=close.index, dtype=int)
        position = 0
        for i, zi in enumerate(z.to_numpy()):
            if np.isnan(zi):
                sig.iat[i] = 0
                continue
            if position == 0:
                if zi <= -self.entry_z:
                    position = 1
                elif zi >= self.entry_z:
                    position = -1
            elif position == 1 and zi >= -self.exit_z:
                position = 0
            elif position == -1 and zi <= self.exit_z:
                position = 0
            sig.iat[i] = position
        return sig.rename("signal")
