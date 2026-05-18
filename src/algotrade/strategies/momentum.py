from __future__ import annotations

import pandas as pd

from algotrade.strategies.base import Signal, Strategy


class Momentum(Strategy):
    name = "momentum"

    def __init__(self, fast: int = 20, slow: int = 50, allow_short: bool = False):
        if fast >= slow:
            raise ValueError("fast must be < slow")
        self.fast = fast
        self.slow = slow
        self.allow_short = allow_short

    def generate(self, bars: pd.DataFrame) -> pd.Series:
        close = bars["close"]
        fast = close.rolling(self.fast).mean()
        slow = close.rolling(self.slow).mean()
        raw = (fast > slow).astype(int)
        if self.allow_short:
            raw = raw.where(fast >= slow, -1)
        sig = raw.where(fast.notna() & slow.notna(), Signal.FLAT)
        return sig.astype(int).rename("signal")
