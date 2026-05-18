from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from algotrade.backtest.execution import CostModel
from algotrade.backtest.metrics import Metrics, compute_metrics
from algotrade.backtest.portfolio import Portfolio, Trade
from algotrade.strategies.base import Strategy


@dataclass
class BacktestResult:
    equity: pd.Series
    positions: pd.Series
    trades: pd.DataFrame
    metrics: Metrics

    def summary(self) -> str:
        m = self.metrics
        return (
            f"total_return : {m.total_return:>8.2%}\n"
            f"CAGR         : {m.cagr:>8.2%}\n"
            f"Sharpe       : {m.sharpe:>8.2f}\n"
            f"Sortino      : {m.sortino:>8.2f}\n"
            f"Calmar       : {m.calmar:>8.2f}\n"
            f"max DD       : {m.max_drawdown:>8.2%}\n"
            f"vol (ann.)   : {m.volatility:>8.2%}\n"
            f"win rate     : {m.win_rate:>8.2%}\n"
            f"profit factor: {m.profit_factor:>8.2f}\n"
            f"trades       : {m.num_trades:>8d}\n"
            f"avg trade    : {m.avg_trade_return:>8.2f}\n"
            f"turnover     : {m.turnover:>8.2f}\n"
            f"fees paid    : {m.total_fees:>8.2f}\n"
            f"slippage cost: {m.total_slippage:>8.2f}\n"
        )


class BacktestEngine:
    """Bar-by-bar engine with t+1 fill, fee+slippage cost, single-symbol.

    Signal at bar t executes at the OPEN of bar t+1, marked at the CLOSE.
    Sizing is full-notional long/short (no leverage, no partial sizing).
    """

    def __init__(self, cost_model: CostModel | None = None, initial_cash: float = 10_000.0):
        self.cost = cost_model or CostModel()
        self.initial_cash = float(initial_cash)

    def run(self, bars: pd.DataFrame, strategy: Strategy) -> BacktestResult:
        if not {"ts", "open", "high", "low", "close", "volume"}.issubset(bars.columns):
            raise ValueError("bars missing required columns")
        bars = bars.sort_values("ts").reset_index(drop=True)
        bars = bars.set_index(pd.DatetimeIndex(bars["ts"]))

        signals = strategy.generate(bars).reindex(bars.index).fillna(0).astype(int)
        target = signals.shift(1).fillna(0).astype(int)

        pf = Portfolio(cash=self.initial_cash)
        equity_curve: list[float] = []
        position_series: list[int] = []

        opens = bars["open"].to_numpy()
        closes = bars["close"].to_numpy()
        vols = bars["volume"].to_numpy()
        index = bars.index
        targets = target.to_numpy()

        for i in range(len(bars)):
            desired = int(targets[i])
            price = float(opens[i])
            bar_dollar_vol = float(vols[i]) * float(closes[i])
            ts = index[i]

            if desired != pf.direction:
                if pf.direction != 0:
                    self._close(pf, ts, price, bar_dollar_vol)
                if desired != 0:
                    self._open(pf, ts, price, desired, bar_dollar_vol)

            mark = float(closes[i])
            equity_curve.append(pf.equity(mark))
            position_series.append(pf.direction)

        if pf.direction != 0:
            self._close(pf, index[-1], float(closes[-1]), float(vols[-1]) * float(closes[-1]))
            equity_curve[-1] = pf.equity(float(closes[-1]))

        equity = pd.Series(equity_curve, index=index, name="equity")
        positions = pd.Series(position_series, index=index, name="position")
        trades_df = self._trades_to_df(pf.trades)
        metrics = compute_metrics(
            equity=equity,
            trades=trades_df,
            fees=pf.fees_paid,
            slippage=pf.slippage_paid,
            turnover=pf.turnover,
        )
        return BacktestResult(equity=equity, positions=positions, trades=trades_df, metrics=metrics)

    def _open(self, pf: Portfolio, ts, price: float, direction: int, bar_dollar_vol: float) -> None:
        notional = pf.cash
        if notional <= 0:
            return
        slip = self.cost.slippage(notional, bar_dollar_vol)
        fill_price = price * (1 + slip * direction)
        qty = (notional / fill_price) * direction
        fee = self.cost.fee(abs(qty * fill_price))
        pf.cash -= qty * fill_price + fee
        pf.qty = qty
        pf.avg_price = fill_price
        pf.direction = direction
        pf.entry_ts = ts
        pf.fees_paid += fee
        pf.slippage_paid += abs(qty) * fill_price * slip
        pf.turnover += abs(qty * fill_price)

    def _close(self, pf: Portfolio, ts, price: float, bar_dollar_vol: float) -> None:
        if pf.direction == 0:
            return
        notional = abs(pf.qty) * price
        slip = self.cost.slippage(notional, bar_dollar_vol)
        fill_price = price * (1 - slip * pf.direction)
        proceeds = pf.qty * fill_price
        fee = self.cost.fee(abs(proceeds))
        pnl = (fill_price - pf.avg_price) * pf.qty - fee
        pf.cash += proceeds - fee
        pf.fees_paid += fee
        pf.slippage_paid += abs(pf.qty) * fill_price * slip
        pf.turnover += abs(proceeds)
        pf.realized_pnl += pnl
        pf.trades.append(
            Trade(
                entry_ts=pf.entry_ts,
                exit_ts=ts,
                direction=pf.direction,
                entry_price=pf.avg_price,
                exit_price=fill_price,
                qty=abs(pf.qty),
                pnl=pnl,
                fees=fee,
            )
        )
        pf.qty = 0.0
        pf.avg_price = 0.0
        pf.direction = 0
        pf.entry_ts = None

    @staticmethod
    def _trades_to_df(trades: list[Trade]) -> pd.DataFrame:
        if not trades:
            return pd.DataFrame(
                columns=["entry_ts", "exit_ts", "direction", "entry_price",
                         "exit_price", "qty", "pnl", "fees"]
            )
        return pd.DataFrame([t.__dict__ for t in trades])
