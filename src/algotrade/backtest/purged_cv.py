from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from algotrade.backtest.engine import BacktestEngine
from algotrade.backtest.execution import CostModel
from algotrade.backtest.metrics import Metrics, compute_metrics
from algotrade.backtest.walkforward import _expand_grid
from algotrade.strategies.base import Strategy


@dataclass
class CVFold:
    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    params: dict = field(default_factory=dict)
    train_metrics: Metrics | None = None
    test_metrics: Metrics | None = None


@dataclass
class PurgedCVResult:
    folds: list[CVFold]
    test_metrics: Metrics
    folds_df: pd.DataFrame

    def summary(self) -> str:
        m = self.test_metrics
        return (
            f"k            : {len(self.folds)}\n"
            f"avg test Sharpe : {self.folds_df['test_sharpe'].mean():.2f}\n"
            f"std test Sharpe : {self.folds_df['test_sharpe'].std(ddof=0):.2f}\n"
            f"agg total_ret   : {m.total_return:.2%}\n"
            f"agg max DD      : {m.max_drawdown:.2%}\n"
        )


class PurgedKFold:
    """López de Prado purged k-fold with embargo.

    Splits the timeline into K contiguous test folds. For each fold:
      • train indices = all bars NOT in the test fold ...
      • ... minus a `purge` window immediately preceding the test fold
        (to remove samples whose labels overlap with test data),
      • ... minus an `embargo` window immediately following the test
        fold (to prevent leakage from serially-correlated features).

    Use this when your strategy/labels depend on multi-bar windows
    (volatility scaling, triple-barrier, etc). For pure 1-bar signals,
    walk-forward is usually sufficient.
    """

    def __init__(self, n_splits: int = 5, purge: int = 0, embargo: int = 0):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        if purge < 0 or embargo < 0:
            raise ValueError("purge and embargo must be >= 0")
        self.n_splits = n_splits
        self.purge = purge
        self.embargo = embargo

    def split(self, n: int) -> Iterable[tuple[np.ndarray, np.ndarray]]:
        edges = np.linspace(0, n, self.n_splits + 1, dtype=int)
        for k in range(self.n_splits):
            test_start, test_end = edges[k], edges[k + 1]
            test_idx = np.arange(test_start, test_end)
            lo = max(test_start - self.purge, 0)
            hi = min(test_end + self.embargo, n)
            train_mask = np.ones(n, dtype=bool)
            train_mask[lo:hi] = False
            train_idx = np.where(train_mask)[0]
            yield train_idx, test_idx


class PurgedCVEngine:
    """Runs a strategy under PurgedKFold, optionally selecting params per fold.

    For each fold:
      • If `param_grid` is provided, pick best params on `train_idx` by `score`.
      • Re-run on `test_idx` and record metrics.
    Aggregates test-window equity into a single OOS curve (concatenating
    fold curves with starting cash reset to the previous fold's final equity,
    so the aggregate reflects compounding).
    """

    def __init__(
        self,
        strategy_cls: type[Strategy],
        n_splits: int = 5,
        purge: int = 0,
        embargo: int = 0,
        param_grid: dict | None = None,
        cost_model: CostModel | None = None,
        initial_cash: float = 10_000.0,
        score=lambda m: m.sharpe,
    ):
        self.cv = PurgedKFold(n_splits=n_splits, purge=purge, embargo=embargo)
        self.strategy_cls = strategy_cls
        self.param_grid = param_grid or {}
        self.cost = cost_model or CostModel()
        self.initial_cash = float(initial_cash)
        self.score = score

    def _run(self, bars: pd.DataFrame, params: dict, cash: float):
        strat = self.strategy_cls(**params)
        return BacktestEngine(cost_model=self.cost, initial_cash=cash).run(bars, strat)

    def _select(self, train_bars: pd.DataFrame) -> tuple[dict, Metrics]:
        best, best_p, best_m = float("-inf"), {}, None
        for params in _expand_grid(self.param_grid):
            try:
                r = self._run(train_bars, params, self.initial_cash)
            except Exception:  # noqa: BLE001
                continue
            s = self.score(r.metrics)
            if s > best:
                best, best_p, best_m = s, params, r.metrics
        if best_m is None:
            best_m = self._run(train_bars, {}, self.initial_cash).metrics
        return best_p, best_m

    def run(self, bars: pd.DataFrame) -> PurgedCVResult:
        bars = bars.sort_values("ts").reset_index(drop=True)
        n = len(bars)
        folds: list[CVFold] = []
        rows: list[dict] = []
        equity_segments: list[pd.Series] = []
        cash = self.initial_cash

        for k, (train_idx, test_idx) in enumerate(self.cv.split(n)):
            train_bars = bars.iloc[train_idx].reset_index(drop=True)
            test_bars = bars.iloc[test_idx].reset_index(drop=True)
            if len(train_bars) < 20 or len(test_bars) < 5:
                continue
            params, train_m = self._select(train_bars)
            test_r = self._run(test_bars, params, cash)
            folds.append(CVFold(fold=k, train_idx=train_idx, test_idx=test_idx,
                                 params=params, train_metrics=train_m,
                                 test_metrics=test_r.metrics))
            equity_segments.append(test_r.equity)
            cash = float(test_r.equity.iloc[-1])
            rows.append({
                "fold": k,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "params": params,
                "train_sharpe": train_m.sharpe,
                "test_sharpe": test_r.metrics.sharpe,
                "test_total_return": test_r.metrics.total_return,
                "test_max_dd": test_r.metrics.max_drawdown,
            })

        if not equity_segments:
            raise RuntimeError("no valid folds (too few bars or bad split)")

        equity = pd.concat(equity_segments)
        equity = equity[~equity.index.duplicated(keep="last")].sort_index()
        agg = compute_metrics(
            equity=equity,
            trades=pd.DataFrame(columns=["pnl"]),
            fees=float(sum(f.test_metrics.total_fees for f in folds)),
            slippage=float(sum(f.test_metrics.total_slippage for f in folds)),
            turnover=float(sum(f.test_metrics.turnover for f in folds)),
        )
        return PurgedCVResult(folds=folds, test_metrics=agg, folds_df=pd.DataFrame(rows))
