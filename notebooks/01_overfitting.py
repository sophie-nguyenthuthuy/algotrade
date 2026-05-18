# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # 01 — Why in-sample Sharpe lies
#
# Goal: demonstrate the gap between in-sample, walk-forward, and purged-CV
# Sharpe for the same strategy on the same data. The bigger the gap, the more
# your in-sample backtest is fooling you.
#
# Run: `python notebooks/01_overfitting.py` (also opens as a notebook in
# VS Code / Jupyter via jupytext).

# %%
from datetime import datetime, timezone
import warnings

import numpy as np
import pandas as pd

from algotrade.backtest import (
    BacktestEngine,
    CostModel,
    PurgedCVEngine,
    WalkForwardEngine,
    bootstrap_sharpe_ci,
    deflated_sharpe,
)
from algotrade.data import BarStore, YahooSource
from algotrade.strategies import Momentum

warnings.filterwarnings("ignore")
pd.set_option("display.float_format", "{:.4f}".format)


# %% [markdown]
# ## Data

# %%
store = BarStore()
bars = store.load(symbol="BTC-USD", interval="1d")
if bars.empty:
    bars = YahooSource().fetch("BTC-USD", start=datetime(2020, 1, 1, tzinfo=timezone.utc))
    store.upsert("yahoo", "BTC-USD", "1d", bars)
print(f"loaded {len(bars):,} bars  {bars['ts'].iloc[0].date()} → {bars['ts'].iloc[-1].date()}")


# %% [markdown]
# ## (1) In-sample Sharpe — what most backtests report
#
# We grid-search momentum on the full dataset and report the best Sharpe.

# %%
cost = CostModel(fee_bps=10, slippage_bps=5)
engine = BacktestEngine(cost_model=cost, initial_cash=10_000)

grid = [(f, s) for f in (10, 20, 40) for s in (50, 100, 150) if f < s]
in_sample_rows = []
for f, s in grid:
    r = engine.run(bars, Momentum(fast=f, slow=s))
    in_sample_rows.append({"fast": f, "slow": s, "sharpe": r.metrics.sharpe,
                           "return": r.metrics.total_return, "max_dd": r.metrics.max_drawdown})
in_sample_df = pd.DataFrame(in_sample_rows).sort_values("sharpe", ascending=False)
print(in_sample_df.head())
in_sample_sharpe = in_sample_df["sharpe"].max()
best = in_sample_df.iloc[0]
print(f"\n→ best in-sample Sharpe: {in_sample_sharpe:.2f}  (fast={int(best['fast'])}, slow={int(best['slow'])})")


# %% [markdown]
# ## (2) Walk-forward Sharpe — picks params on train, evaluates on test
#
# This is the minimum honest evaluation: no information about the test
# window is allowed into parameter selection.

# %%
wf = WalkForwardEngine(
    train_bars=252, test_bars=63, strategy_cls=Momentum,
    param_grid={"fast": [10, 20, 40], "slow": [50, 100, 150]},
    cost_model=cost, initial_cash=10_000,
)
wf_result = wf.run(bars)
wf_sharpe = wf_result.metrics.sharpe
print(f"walk-forward: {len(wf_result.folds)} folds")
print(f"  OOS Sharpe : {wf_sharpe:.2f}")
print(f"  OOS return : {wf_result.metrics.total_return:.2%}")
print(f"  OOS max DD : {wf_result.metrics.max_drawdown:.2%}")


# %% [markdown]
# ## (3) Purged k-fold with embargo — the strictest evaluation
#
# Train folds exclude bars adjacent to test folds (purge + embargo). For
# feature-based strategies with multi-bar labels this matters most.

# %%
pcv = PurgedCVEngine(
    strategy_cls=Momentum, n_splits=5, purge=5, embargo=5,
    param_grid={"fast": [10, 20, 40], "slow": [50, 100, 150]},
    cost_model=cost, initial_cash=10_000,
)
pcv_result = pcv.run(bars)
pcv_sharpe = pcv_result.test_metrics.sharpe
print(f"purged-CV: {len(pcv_result.folds)} folds")
print(f"  OOS Sharpe : {pcv_sharpe:.2f}")
print(f"  OOS return : {pcv_result.test_metrics.total_return:.2%}")


# %% [markdown]
# ## (4) Statistical significance of the in-sample winner

# %%
in_sample_returns = engine.run(bars, Momentum(fast=int(best["fast"]), slow=int(best["slow"]))).equity.pct_change().dropna()
ci = bootstrap_sharpe_ci(in_sample_returns, n_resamples=1000)
print(f"in-sample bootstrap 95% CI: [{ci.lo:.2f}, {ci.hi:.2f}]  (point {ci.point:.2f})")

dsr = deflated_sharpe(observed_sharpe=in_sample_sharpe, n_trials=len(grid),
                     n_observations=len(in_sample_returns),
                     skew=float(in_sample_returns.skew()),
                     kurt=float(in_sample_returns.kurt() + 3))
print(f"deflated Sharpe probability (true SR > 0): {dsr:.2%}")


# %% [markdown]
# ## (5) The summary that matters

# %%
print("\nSharpe across evaluation regimes")
print("=" * 50)
print(f"  in-sample (best of {len(grid)})  : {in_sample_sharpe:>5.2f}")
print(f"  walk-forward             : {wf_sharpe:>5.2f}")
print(f"  purged-CV                : {pcv_sharpe:>5.2f}")
print(f"  CI lower bound (in-samp) : {ci.lo:>5.2f}")
print(f"\nDeflated SR (real?)        : {dsr:.0%}")
print(f"Degradation in-samp → OOS  : {(in_sample_sharpe - wf_sharpe):.2f} ({(in_sample_sharpe - wf_sharpe) / max(in_sample_sharpe, 0.01):.0%})")


# %% [markdown]
# ## Takeaway
#
# - In-sample Sharpe is an upper bound, not an estimate.
# - The gap between in-sample and walk-forward Sharpe is your overfit penalty.
# - Deflated SR penalizes you for the grid you searched. A DSR < 95% means
#   the strategy is not statistically distinguishable from luck.
# - **Report walk-forward and purged-CV numbers in any honest backtest.**
