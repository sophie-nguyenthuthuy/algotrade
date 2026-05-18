from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from algotrade.backtest.execution import CostModel
from algotrade.backtest.metrics import Metrics, compute_metrics
from algotrade.portfolio.allocator import Allocator, EqualWeight
from algotrade.portfolio.risk import RiskContext, RiskStack
from algotrade.portfolio.strategy import PortfolioStrategy


@dataclass
class PortfolioBacktestResult:
    equity: pd.Series
    weights: pd.DataFrame
    positions_qty: pd.DataFrame
    trades: pd.DataFrame
    metrics: Metrics

    def summary(self) -> str:
        m = self.metrics
        return (
            f"total_return : {m.total_return:>8.2%}\n"
            f"CAGR         : {m.cagr:>8.2%}\n"
            f"Sharpe       : {m.sharpe:>8.2f}\n"
            f"Sortino      : {m.sortino:>8.2f}\n"
            f"max DD       : {m.max_drawdown:>8.2%}\n"
            f"vol (ann.)   : {m.volatility:>8.2%}\n"
            f"trades       : {m.num_trades:>8d}\n"
            f"fees paid    : {m.total_fees:>8.2f}\n"
            f"slippage cost: {m.total_slippage:>8.2f}\n"
        )


class PortfolioBacktestEngine:
    """Multi-symbol backtest engine.

    Each bar:
      1. Sub-strategies produce per-symbol signals
      2. Allocator → target weights (using rolling returns history)
      3. Risk stack adjusts weights
      4. Trades to rebalance at next bar's open (t+1 fill)
      5. Mark-to-market at next bar's close

    Per-symbol cost is fee_bps + participation-scaled slippage. Cash side
    is exact accounting; no implicit borrowing — gross exposure can exceed
    cash only if your Allocator/Risk explicitly permits leverage (and the
    backtest treats negative cash as a non-interest-bearing margin loan).
    """

    def __init__(
        self,
        cost_model: CostModel | None = None,
        initial_cash: float = 10_000.0,
        allocator: Allocator | None = None,
        risk: RiskStack | None = None,
        returns_lookback: int = 60,
    ):
        self.cost = cost_model or CostModel()
        self.initial_cash = float(initial_cash)
        self.allocator = allocator or EqualWeight()
        self.risk = risk or RiskStack()
        self.returns_lookback = int(returns_lookback)

    @staticmethod
    def _align_panel(panel: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        opens, closes, vols = {}, {}, {}
        for sym, bars in panel.items():
            df = bars.sort_values("ts").reset_index(drop=True).copy()
            df.index = pd.DatetimeIndex(df["ts"])
            opens[sym] = df["open"]
            closes[sym] = df["close"]
            vols[sym] = df["volume"]
        open_df = pd.DataFrame(opens).sort_index()
        close_df = pd.DataFrame(closes).sort_index()
        vol_df = pd.DataFrame(vols).sort_index()
        idx = open_df.dropna(how="all").index
        return open_df.loc[idx].ffill(), close_df.loc[idx].ffill(), vol_df.loc[idx].fillna(0)

    def run(
        self,
        panel: dict[str, pd.DataFrame],
        strategy: PortfolioStrategy,
    ) -> PortfolioBacktestResult:
        opens, closes, vols = self._align_panel(panel)
        symbols = list(opens.columns)
        signals = strategy.generate(panel).reindex(opens.index, columns=symbols).fillna(0).astype(int)

        log_ret = np.log(closes / closes.shift(1))

        cash = self.initial_cash
        qty = pd.Series(0.0, index=symbols)
        high_water = self.initial_cash

        target_signal = signals.shift(1).fillna(0).astype(int)
        equity_curve: list[float] = []
        weight_rows: list[pd.Series] = []
        qty_rows: list[pd.Series] = []
        trades: list[dict] = []
        fees_paid = 0.0
        slippage_paid = 0.0
        turnover = 0.0

        for i in range(len(opens)):
            ts = opens.index[i]
            row_open = opens.iloc[i]
            row_close = closes.iloc[i]
            row_vol = vols.iloc[i]
            sig_row = target_signal.iloc[i]

            hist = log_ret.iloc[max(0, i - self.returns_lookback):i] if i > 0 else None
            proposed = self.allocator.weights(sig_row, row_open, hist)
            proposed = proposed.reindex(symbols).fillna(0.0)

            mark_value = float((qty * row_open).sum())
            equity = cash + mark_value
            ctx = RiskContext(ts=ts, equity=equity, high_water=high_water,
                              weights_proposed=proposed, prices=row_open)
            target_weights = self.risk.apply(ctx).reindex(symbols).fillna(0.0)

            target_dollar = target_weights * equity
            current_dollar = qty * row_open
            delta_dollar = target_dollar - current_dollar

            for sym in symbols:
                dd = float(delta_dollar[sym])
                if abs(dd) < 1e-9 or row_open[sym] <= 0:
                    continue
                bar_dv = float(row_vol[sym]) * float(row_open[sym])
                slip = self.cost.slippage(abs(dd), bar_dv)
                direction = 1 if dd > 0 else -1
                fill_price = float(row_open[sym]) * (1 + slip * direction)
                trade_qty = dd / fill_price
                fee = self.cost.fee(abs(dd))

                cash -= trade_qty * fill_price + fee
                qty[sym] += trade_qty
                fees_paid += fee
                slippage_paid += abs(dd) * slip
                turnover += abs(dd)
                trades.append({
                    "ts": ts, "symbol": sym, "direction": direction,
                    "qty": trade_qty, "fill_price": fill_price, "fee": fee,
                    "slippage_cost": abs(dd) * slip,
                })

            close_mark = float((qty * row_close).sum())
            equity_close = cash + close_mark
            high_water = max(high_water, equity_close)
            equity_curve.append(equity_close)
            weight_rows.append((qty * row_close / equity_close).rename(ts) if equity_close > 0
                               else pd.Series(0.0, index=symbols, name=ts))
            qty_rows.append(qty.copy().rename(ts))

        equity = pd.Series(equity_curve, index=opens.index, name="equity")
        weights = pd.DataFrame(weight_rows)
        qty_df = pd.DataFrame(qty_rows)
        trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(
            columns=["ts", "symbol", "direction", "qty", "fill_price", "fee", "slippage_cost"]
        )

        per_trade_pnl = self._infer_round_trip_pnl(trades_df, closes)
        metrics = compute_metrics(
            equity=equity,
            trades=per_trade_pnl,
            fees=fees_paid,
            slippage=slippage_paid,
            turnover=turnover,
        )
        return PortfolioBacktestResult(
            equity=equity, weights=weights, positions_qty=qty_df,
            trades=trades_df, metrics=metrics,
        )

    @staticmethod
    def _infer_round_trip_pnl(trades_df: pd.DataFrame, closes: pd.DataFrame) -> pd.DataFrame:
        """Approximate per-trade PnL: net each round-trip per symbol."""
        if trades_df.empty:
            return pd.DataFrame(columns=["pnl"])
        rows: list[dict] = []
        for sym, group in trades_df.groupby("symbol"):
            pos = 0.0
            cost = 0.0
            entry_ts = None
            for _, t in group.iterrows():
                q = t["qty"]
                price = t["fill_price"]
                fee = t["fee"]
                if pos == 0 and q != 0:
                    pos = q
                    cost = q * price + fee
                    entry_ts = t["ts"]
                else:
                    new_pos = pos + q
                    if new_pos == 0 or np.sign(new_pos) != np.sign(pos):
                        proceeds = q * price - fee
                        pnl = -(cost + proceeds)
                        rows.append({"symbol": sym, "entry_ts": entry_ts,
                                     "exit_ts": t["ts"], "pnl": pnl})
                        if new_pos != 0:
                            pos = new_pos
                            cost = new_pos * price + fee
                            entry_ts = t["ts"]
                        else:
                            pos = 0.0
                            cost = 0.0
                            entry_ts = None
                    else:
                        cost += q * price + fee
                        pos = new_pos
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["pnl"])
