from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class RiskContext:
    ts: pd.Timestamp
    equity: float
    high_water: float
    weights_proposed: pd.Series
    prices: pd.Series
    halted: bool = False


class RiskGuard(ABC):
    """Mutates proposed weights (or sets `halted`) given live portfolio state.

    Guards run in order; downstream guards see upstream guards' adjustments.
    """

    @abstractmethod
    def apply(self, ctx: RiskContext) -> pd.Series:
        ...


class PositionCap(RiskGuard):
    """Hard cap on absolute weight per leg."""

    def __init__(self, max_leg_weight: float = 0.4):
        self.cap = float(max_leg_weight)

    def apply(self, ctx: RiskContext) -> pd.Series:
        return ctx.weights_proposed.clip(-self.cap, self.cap)


class GrossLeverageCap(RiskGuard):
    """Hard cap on Σ|w|. Scales down proportionally if exceeded."""

    def __init__(self, max_gross: float = 1.5):
        self.cap = float(max_gross)

    def apply(self, ctx: RiskContext) -> pd.Series:
        gross = ctx.weights_proposed.abs().sum()
        if gross <= self.cap or gross == 0:
            return ctx.weights_proposed
        return ctx.weights_proposed * (self.cap / gross)


class DrawdownBreaker(RiskGuard):
    """Flatten everything (and stay halted) when DD exceeds threshold.

    `cooldown_bars`: bars of forced flat after a trip; after cooldown, the
    high-water mark is reset to the current equity so the strategy can
    resume scaling positions.
    """

    def __init__(self, max_drawdown: float = 0.20, cooldown_bars: int = 0):
        if not 0 < max_drawdown <= 1.0:
            raise ValueError("max_drawdown must be in (0, 1]")
        self.threshold = float(max_drawdown)
        self.cooldown_bars = int(cooldown_bars)
        self._cooldown_left = 0
        self._tripped_at: pd.Timestamp | None = None

    def apply(self, ctx: RiskContext) -> pd.Series:
        flat = pd.Series(0.0, index=ctx.weights_proposed.index)
        if self._cooldown_left > 0:
            self._cooldown_left -= 1
            ctx.halted = True
            return flat

        dd = ctx.equity / ctx.high_water - 1.0 if ctx.high_water > 0 else 0.0
        if dd <= -self.threshold:
            ctx.halted = True
            self._cooldown_left = max(self.cooldown_bars - 1, 0)
            self._tripped_at = ctx.ts
            return flat
        return ctx.weights_proposed


@dataclass
class RiskStack:
    """Run a list of guards in order. Empty stack is a no-op."""

    guards: list[RiskGuard] = field(default_factory=list)

    def apply(self, ctx: RiskContext) -> pd.Series:
        w = ctx.weights_proposed
        for guard in self.guards:
            ctx.weights_proposed = w
            w = guard.apply(ctx)
        return w
