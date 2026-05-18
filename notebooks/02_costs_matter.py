# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # 02 — Costs are the difference between alpha and noise
#
# The same strategy at 0 / 10 / 30 / 100 bps round-turn cost. Headline returns
# look great at 0 bps; most "edges" evaporate by 30 bps.

# %%
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import pandas as pd

from algotrade.backtest import BacktestEngine, CostModel
from algotrade.data import BarStore, YahooSource
from algotrade.strategies import Momentum

pd.set_option("display.float_format", "{:.4f}".format)


# %%
store = BarStore()
bars = store.load(symbol="BTC-USD", interval="1d")
if bars.empty:
    bars = YahooSource().fetch("BTC-USD", start=datetime(2020, 1, 1, tzinfo=timezone.utc))
    store.upsert("yahoo", "BTC-USD", "1d", bars)
print(f"bars: {len(bars):,}")


# %% [markdown]
# ## Run the same strategy at four cost levels

# %%
fee_levels = [0, 10, 30, 100]   # round-turn bps; slippage scales similarly
curves: dict[int, pd.Series] = {}
rows = []
for fee in fee_levels:
    engine = BacktestEngine(
        cost_model=CostModel(fee_bps=fee, slippage_bps=max(fee // 2, 1)),
        initial_cash=10_000,
    )
    r = engine.run(bars, Momentum(fast=20, slow=50))
    curves[fee] = r.equity
    rows.append({
        "fee_bps": fee,
        "total_return": r.metrics.total_return,
        "sharpe": r.metrics.sharpe,
        "max_dd": r.metrics.max_drawdown,
        "num_trades": r.metrics.num_trades,
        "fees_paid": r.metrics.total_fees,
    })
table = pd.DataFrame(rows)
print(table.to_string(index=False))


# %% [markdown]
# ## Equity curves

# %%
fig, ax = plt.subplots(figsize=(10, 5))
for fee, curve in curves.items():
    ax.plot(curve.index, curve.values, label=f"{fee} bps")
ax.set_title("Same momentum strategy at increasing round-turn costs")
ax.set_ylabel("equity ($10k initial)")
ax.legend(title="round-turn cost")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("notebooks/02_costs.png", dpi=110)
print("wrote notebooks/02_costs.png")


# %% [markdown]
# ## Cost-adjusted Sharpe degradation

# %%
zero_cost_sharpe = float(table[table.fee_bps == 0]["sharpe"].iloc[0])
print(f"\nSharpe at  0 bps  : {zero_cost_sharpe:.2f}")
for fee in fee_levels[1:]:
    s = float(table[table.fee_bps == fee]["sharpe"].iloc[0])
    erosion = (zero_cost_sharpe - s) / zero_cost_sharpe if zero_cost_sharpe > 0 else 0
    print(f"Sharpe at {fee:>3} bps  : {s:.2f}   (-{erosion:.0%})")


# %% [markdown]
# ## Takeaway
#
# - 10 bps round-turn is *optimistic* for crypto retail and unrealistic for
#   small-caps; backtest with the actual costs your venue/size will see.
# - Strategies with high turnover are most sensitive — measure
#   `total_fees / total_return` not just headline Sharpe.
# - The honest move: report Sharpe at multiple cost levels in any tearsheet.
