# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # 03 — Regime-conditional strategy selection
#
# Single strategies have regimes they love and regimes that punish them.
# A simple gate that picks a strategy *based on the current regime* often
# outperforms either component alone.

# %%
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algotrade.backtest import BacktestEngine, CostModel
from algotrade.data import BarStore, YahooSource
from algotrade.research import Regime, RegimeDetector
from algotrade.strategies import MeanReversion, Momentum
from algotrade.strategies.base import Strategy

pd.set_option("display.float_format", "{:.4f}".format)


# %%
store = BarStore()
bars = store.load(symbol="BTC-USD", interval="1d")
if bars.empty:
    bars = YahooSource().fetch("BTC-USD", start=datetime(2020, 1, 1, tzinfo=timezone.utc))
    store.upsert("yahoo", "BTC-USD", "1d", bars)


# %% [markdown]
# ## Baseline: each strategy alone

# %%
cost = CostModel(fee_bps=10, slippage_bps=5)
engine = BacktestEngine(cost_model=cost, initial_cash=10_000)

mom_result = engine.run(bars, Momentum(fast=20, slow=50))
mr_result = engine.run(bars, MeanReversion(lookback=20, entry_z=1.5, exit_z=0.25))
print(f"momentum alone     : Sharpe {mom_result.metrics.sharpe:.2f}, return {mom_result.metrics.total_return:.2%}")
print(f"mean reversion alone: Sharpe {mr_result.metrics.sharpe:.2f}, return {mr_result.metrics.total_return:.2%}")


# %% [markdown]
# ## Where does each strategy actually make money?

# %%
detector = RegimeDetector(trend_window=100, vol_window=30, vol_quantile=0.66)
bars_indexed = bars.copy()
bars_indexed.index = pd.DatetimeIndex(bars_indexed["ts"])
regimes = detector.label(bars_indexed)

mom_ret = mom_result.equity.pct_change().fillna(0)
mr_ret = mr_result.equity.pct_change().fillna(0)
df = pd.DataFrame({"regime": regimes, "momentum": mom_ret, "mean_rev": mr_ret}).dropna()

by_regime = df.groupby("regime")[["momentum", "mean_rev"]].agg(["mean", "count"])
by_regime.index = by_regime.index.map(lambda i: Regime(int(i)).name.lower() if not np.isnan(i) else "nan")
print("\navg daily return per regime")
print(by_regime.round(5))


# %% [markdown]
# ## Build a regime-gated ensemble
#
# Rule:
#   • bull/calm  → momentum
#   • bull/storm → momentum (high vol but trending)
#   • bear/calm  → flat
#   • bear/storm → mean reversion (vol clustering implies reversion)

# %%
class RegimeGated(Strategy):
    name = "regime_gated"

    def __init__(self, detector: RegimeDetector, mom: Momentum, mr: MeanReversion):
        self.detector = detector
        self.mom = mom
        self.mr = mr

    def generate(self, bars: pd.DataFrame) -> pd.Series:
        regime = self.detector.label(bars)
        regime.index = bars.index
        mom_sig = self.mom.generate(bars)
        mr_sig = self.mr.generate(bars)

        out = pd.Series(0, index=bars.index, dtype=int)
        mask_bull = regime.isin([int(Regime.BULL_LOW_VOL), int(Regime.BULL_HIGH_VOL)])
        mask_bear_storm = regime == int(Regime.BEAR_HIGH_VOL)
        out.loc[mask_bull] = mom_sig.loc[mask_bull]
        out.loc[mask_bear_storm] = mr_sig.loc[mask_bear_storm]
        return out


gated = engine.run(bars, RegimeGated(detector, Momentum(20, 50), MeanReversion(20, 1.5, 0.25)))
print(f"\nregime-gated ensemble:")
print(f"  Sharpe       : {gated.metrics.sharpe:.2f}")
print(f"  total_return : {gated.metrics.total_return:.2%}")
print(f"  max DD       : {gated.metrics.max_drawdown:.2%}")
print(f"  num_trades   : {gated.metrics.num_trades}")


# %% [markdown]
# ## Equity curves

# %%
fig, ax = plt.subplots(figsize=(10, 5))
for label, r in [("momentum", mom_result), ("mean_rev", mr_result), ("regime-gated", gated)]:
    ax.plot(r.equity.index, r.equity.values, label=f"{label} (Sharpe {r.metrics.sharpe:.2f})")
ax.set_title("Regime-gated ensemble vs components — BTC-USD daily")
ax.set_ylabel("equity ($10k initial)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("notebooks/03_regime.png", dpi=110)
print("wrote notebooks/03_regime.png")


# %% [markdown]
# ## Takeaway
#
# - Single-strategy backtests average over regimes you don't actually
#   want to trade in. Conditioning on regime usually reduces drawdown
#   even when total return barely changes.
# - The gate rule here is intentionally naive — it's a demo of the
#   pattern, not a tuned strategy. A real implementation would optimize
#   the regime → strategy mapping per asset / per cost level.
