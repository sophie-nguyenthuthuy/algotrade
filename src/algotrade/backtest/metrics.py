from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class Metrics:
    total_return: float
    cagr: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    volatility: float
    win_rate: float
    profit_factor: float
    num_trades: int
    avg_trade_return: float
    turnover: float
    total_fees: float
    total_slippage: float

    def to_dict(self) -> dict:
        return asdict(self)


def _periods_per_year(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        return 252.0
    delta = (index[-1] - index[0]).total_seconds()
    if delta <= 0:
        return 252.0
    per_day = (len(index) - 1) / (delta / 86400)
    return per_day * 365


def compute_metrics(
    equity: pd.Series,
    trades: pd.DataFrame,
    fees: float = 0.0,
    slippage: float = 0.0,
    turnover: float = 0.0,
    rf_rate: float = 0.0,
) -> Metrics:
    equity = equity.dropna()
    if len(equity) < 2:
        return Metrics(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, turnover, fees, slippage)

    returns = equity.pct_change().dropna()
    ppy = _periods_per_year(equity.index)
    rf_per = rf_rate / ppy

    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1)
    years = (equity.index[-1] - equity.index[0]).total_seconds() / (365 * 86400)
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1) if years > 0 else 0.0

    excess = returns - rf_per
    vol = float(returns.std(ddof=0) * np.sqrt(ppy))
    sharpe = float(excess.mean() / returns.std(ddof=0) * np.sqrt(ppy)) if returns.std(ddof=0) > 0 else 0.0

    downside = returns[returns < 0]
    dd_std = float(downside.std(ddof=0)) if len(downside) > 1 else 0.0
    sortino = float(excess.mean() / dd_std * np.sqrt(ppy)) if dd_std > 0 else 0.0

    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    max_dd = float(drawdown.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    if trades.empty:
        win_rate = 0.0
        profit_factor = 0.0
        avg_trade = 0.0
        n_trades = 0
    else:
        pnl = trades["pnl"]
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        win_rate = float(len(wins) / len(pnl))
        profit_factor = float(wins.sum() / abs(losses.sum())) if losses.sum() != 0 else float("inf")
        avg_trade = float(pnl.mean())
        n_trades = int(len(pnl))

    return Metrics(
        total_return=total_return,
        cagr=cagr,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=max_dd,
        volatility=vol,
        win_rate=win_rate,
        profit_factor=profit_factor,
        num_trades=n_trades,
        avg_trade_return=avg_trade,
        turnover=float(turnover),
        total_fees=float(fees),
        total_slippage=float(slippage),
    )
