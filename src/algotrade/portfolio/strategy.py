from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from algotrade.strategies.base import Strategy


@dataclass
class PortfolioStrategy:
    """Multi-symbol wrapper: one Strategy per symbol → signal DataFrame.

    `generate(panel)` takes a dict[symbol -> bars DataFrame] and returns a
    DataFrame of signals (index=union of timestamps, cols=symbols, values
    in {-1, 0, 1}). The portfolio engine consumes this output and routes
    it through an Allocator + risk stack.
    """

    legs: dict[str, Strategy]

    @property
    def name(self) -> str:
        return "+".join(f"{s}:{leg.name}" for s, leg in self.legs.items())

    def generate(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out: dict[str, pd.Series] = {}
        for symbol, bars in panel.items():
            if symbol not in self.legs:
                continue
            sig = self.legs[symbol].generate(bars).copy()
            sig.index = pd.DatetimeIndex(bars["ts"].to_numpy())
            out[symbol] = sig
        if not out:
            raise ValueError("no overlap between panel symbols and strategy legs")
        df = pd.DataFrame(out).sort_index()
        return df.fillna(0).astype(int)
