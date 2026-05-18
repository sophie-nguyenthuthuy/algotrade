from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Allocator(ABC):
    """Maps a signal row (cols=symbols, values in {-1, 0, 1}) to a
    target-weight row summing to ≤ gross_leverage."""

    @abstractmethod
    def weights(
        self,
        signals: pd.Series,
        prices: pd.Series,
        history_returns: pd.DataFrame | None,
    ) -> pd.Series:
        ...


class EqualWeight(Allocator):
    """Each active leg gets 1/N of capital, signed by signal."""

    def __init__(self, gross_leverage: float = 1.0):
        self.gross_leverage = float(gross_leverage)

    def weights(self, signals, prices, history_returns=None):
        active = signals[signals != 0]
        if active.empty:
            return pd.Series(0.0, index=signals.index)
        w = pd.Series(0.0, index=signals.index)
        w.loc[active.index] = (self.gross_leverage / len(active)) * np.sign(active)
        return w


class SignalWeighted(Allocator):
    """Weight proportional to signal magnitude (useful for continuous signals)."""

    def __init__(self, gross_leverage: float = 1.0):
        self.gross_leverage = float(gross_leverage)

    def weights(self, signals, prices, history_returns=None):
        s = signals.astype(float)
        denom = s.abs().sum()
        if denom == 0:
            return pd.Series(0.0, index=s.index)
        return self.gross_leverage * s / denom


class VolTarget(Allocator):
    """Per-leg inverse-vol weights, scaled so portfolio ex-ante vol ≈ target.

    Requires `history_returns` (rolling window of log-returns per symbol).
    Falls back to equal-weight if history is unavailable.
    """

    def __init__(
        self,
        target_annual_vol: float = 0.15,
        lookback: int = 60,
        periods_per_year: int = 252,
        max_leg_weight: float = 0.50,
        gross_leverage_cap: float = 2.0,
    ):
        self.target = float(target_annual_vol)
        self.lookback = lookback
        self.ppy = periods_per_year
        self.max_leg_weight = float(max_leg_weight)
        self.gross_cap = float(gross_leverage_cap)

    def weights(self, signals, prices, history_returns):
        active = signals[signals != 0]
        if active.empty:
            return pd.Series(0.0, index=signals.index)
        if history_returns is None or history_returns.empty:
            return EqualWeight().weights(signals, prices)

        rets = history_returns[active.index].tail(self.lookback).dropna(how="all")
        if rets.shape[0] < 5:
            return EqualWeight().weights(signals, prices)

        per_leg_vol = rets.std(ddof=0) * np.sqrt(self.ppy)
        per_leg_vol = per_leg_vol.replace(0, np.nan).fillna(per_leg_vol.median() or 1.0)

        inv_vol = 1.0 / per_leg_vol
        inv_vol = inv_vol / inv_vol.sum()
        signed = inv_vol * np.sign(active)
        signed = signed.clip(-self.max_leg_weight, self.max_leg_weight)

        cov = rets.cov().fillna(0).to_numpy() * self.ppy
        w = signed.to_numpy()
        port_var = float(w @ cov @ w)
        port_vol = np.sqrt(max(port_var, 1e-12))
        scale = self.target / port_vol if port_vol > 0 else 1.0
        scale = min(scale, self.gross_cap / max(np.abs(signed).sum(), 1e-9))

        weights = pd.Series(0.0, index=signals.index)
        weights.loc[active.index] = signed * scale
        return weights
