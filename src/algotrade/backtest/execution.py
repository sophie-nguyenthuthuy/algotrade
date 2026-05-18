from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CostModel:
    """Fee + slippage model.

    fee_bps: round-turn fee per fill, in basis points of notional.
    slippage_bps: linear slippage in bps, scaled by participation
                  (fill_notional / bar_dollar_volume), clamped to [0, max_bps].
    max_slippage_bps: hard cap to keep pathological bars sane.
    """

    fee_bps: float = 10.0
    slippage_bps: float = 5.0
    max_slippage_bps: float = 100.0

    def slippage(self, notional: float, bar_dollar_volume: float) -> float:
        if bar_dollar_volume <= 0 or notional <= 0:
            return 0.0
        participation = min(notional / bar_dollar_volume, 1.0)
        bps = min(self.slippage_bps * (participation * 100), self.max_slippage_bps)
        return bps / 1e4

    def fee(self, notional: float) -> float:
        return abs(notional) * (self.fee_bps / 1e4)
