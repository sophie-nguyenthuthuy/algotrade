from __future__ import annotations

import pandas as pd

from algotrade.strategies.base import Strategy


class DonchianBreakout(Strategy):
    name = "breakout"

    def __init__(self, entry: int = 20, exit: int = 10):
        if exit >= entry:
            raise ValueError("exit window must be < entry window")
        self.entry = entry
        self.exit = exit

    def generate(self, bars: pd.DataFrame) -> pd.Series:
        high = bars["high"]
        low = bars["low"]
        close = bars["close"]

        entry_high = high.shift(1).rolling(self.entry).max()
        exit_low = low.shift(1).rolling(self.exit).min()

        sig = pd.Series(0, index=close.index, dtype=int)
        position = 0
        for i in range(len(close)):
            c = close.iat[i]
            eh = entry_high.iat[i]
            el = exit_low.iat[i]
            if pd.isna(eh) or pd.isna(el):
                sig.iat[i] = 0
                continue
            if position == 0 and c > eh:
                position = 1
            elif position == 1 and c < el:
                position = 0
            sig.iat[i] = position
        return sig.rename("signal")
