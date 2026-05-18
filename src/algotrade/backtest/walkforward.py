from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import pandas as pd

from algotrade.backtest.engine import BacktestEngine, BacktestResult
from algotrade.backtest.execution import CostModel
from algotrade.backtest.metrics import Metrics, compute_metrics
from algotrade.features.cache import CachedFeatureSet
from algotrade.strategies.base import Strategy


@dataclass
class FoldResult:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    params: dict
    train_metrics: Metrics
    test_metrics: Metrics


@dataclass
class WalkForwardResult:
    folds: list[FoldResult]
    equity: pd.Series
    metrics: Metrics
    folds_df: pd.DataFrame = field(init=False)

    def __post_init__(self) -> None:
        rows = []
        for f in self.folds:
            row = {
                "fold": f.fold,
                "train_start": f.train_start,
                "train_end": f.train_end,
                "test_start": f.test_start,
                "test_end": f.test_end,
                "params": f.params,
            }
            row.update({f"train_{k}": v for k, v in f.train_metrics.to_dict().items()})
            row.update({f"test_{k}": v for k, v in f.test_metrics.to_dict().items()})
            rows.append(row)
        self.folds_df = pd.DataFrame(rows)

    def summary(self) -> str:
        m = self.metrics
        return (
            f"folds        : {len(self.folds)}\n"
            f"oos return   : {m.total_return:>8.2%}\n"
            f"oos CAGR     : {m.cagr:>8.2%}\n"
            f"oos Sharpe   : {m.sharpe:>8.2f}\n"
            f"oos max DD   : {m.max_drawdown:>8.2%}\n"
            f"oos trades   : {m.num_trades:>8d}\n"
            f"oos win rate : {m.win_rate:>8.2%}\n"
        )


def _expand_grid(grid: dict[str, Iterable]) -> list[dict]:
    if not grid:
        return [{}]
    keys = list(grid)
    values = [list(grid[k]) for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


class WalkForwardEngine:
    """Anchored or rolling walk-forward with optional in-sample grid search.

    For each (train, test) split:
      1. Train: pick best params on train window by `score` (default: Sharpe).
      2. Test: run those params on the immediately following test window.
      3. Stitch test-window equity curves end-to-end → out-of-sample equity.

    The OOS curve is what you actually trade: zero look-ahead, costs included.
    """

    def __init__(
        self,
        train_bars: int,
        test_bars: int,
        strategy_cls: type[Strategy],
        param_grid: dict[str, Iterable] | None = None,
        cost_model: CostModel | None = None,
        initial_cash: float = 10_000.0,
        score: Callable[[Metrics], float] = lambda m: m.sharpe,
        anchored: bool = False,
        step: int | None = None,
        feature_cache: CachedFeatureSet | None = None,
    ):
        if train_bars < 50:
            raise ValueError("train_bars must be >= 50")
        if test_bars < 10:
            raise ValueError("test_bars must be >= 10")
        self.train_bars = train_bars
        self.test_bars = test_bars
        self.strategy_cls = strategy_cls
        self.param_grid = param_grid or {}
        self.cost_model = cost_model or CostModel()
        self.initial_cash = float(initial_cash)
        self.score = score
        self.anchored = anchored
        self.step = step or test_bars
        self.feature_cache = feature_cache

    def _splits(self, n: int):
        start = 0
        fold = 0
        while True:
            train_end = start + self.train_bars
            test_end = train_end + self.test_bars
            if test_end > n:
                return
            train_start = 0 if self.anchored else start
            yield fold, train_start, train_end, train_end, test_end
            start += self.step
            fold += 1

    def _run_once(self, bars: pd.DataFrame, params: dict, features: pd.DataFrame | None = None) -> BacktestResult:
        strat = self.strategy_cls(**params)
        if features is not None and hasattr(strat, "attach_features"):
            strat.attach_features(features)
        engine = BacktestEngine(cost_model=self.cost_model, initial_cash=self.initial_cash)
        return engine.run(bars, strat)

    def _select_params(
        self, train_bars: pd.DataFrame, train_features: pd.DataFrame | None = None,
    ) -> tuple[dict, Metrics]:
        best_score = float("-inf")
        best_params: dict = {}
        best_metrics: Metrics | None = None
        for params in _expand_grid(self.param_grid):
            try:
                result = self._run_once(train_bars, params, train_features)
            except Exception:  # noqa: BLE001
                continue
            s = self.score(result.metrics)
            if s > best_score:
                best_score = s
                best_params = params
                best_metrics = result.metrics
        if best_metrics is None:
            best_metrics = self._run_once(train_bars, {}, train_features).metrics
        return best_params, best_metrics

    def run(self, bars: pd.DataFrame) -> WalkForwardResult:
        bars = bars.sort_values("ts").reset_index(drop=True)
        if self.feature_cache is not None:
            self.feature_cache.fit(bars)
        folds: list[FoldResult] = []
        oos_equity_segments: list[pd.Series] = []
        equity_anchor = self.initial_cash

        for fold, ts0, ts1, te0, te1 in self._splits(len(bars)):
            train_slice = bars.iloc[ts0:ts1]
            test_slice = bars.iloc[te0:te1]
            train_features = self.feature_cache.slice(ts0, ts1) if self.feature_cache else None
            test_features = self.feature_cache.slice(te0, te1) if self.feature_cache else None
            params, train_metrics = self._select_params(train_slice, train_features)
            test_strat = self.strategy_cls(**params)
            if test_features is not None and hasattr(test_strat, "attach_features"):
                test_strat.attach_features(test_features)
            test_result = BacktestEngine(
                cost_model=self.cost_model, initial_cash=equity_anchor
            ).run(test_slice, test_strat)
            folds.append(
                FoldResult(
                    fold=fold,
                    train_start=pd.Timestamp(train_slice["ts"].iloc[0]),
                    train_end=pd.Timestamp(train_slice["ts"].iloc[-1]),
                    test_start=pd.Timestamp(test_slice["ts"].iloc[0]),
                    test_end=pd.Timestamp(test_slice["ts"].iloc[-1]),
                    params=params,
                    train_metrics=train_metrics,
                    test_metrics=test_result.metrics,
                )
            )
            seg = test_result.equity
            oos_equity_segments.append(seg)
            equity_anchor = float(seg.iloc[-1])

        if not oos_equity_segments:
            raise RuntimeError("not enough bars for any walk-forward fold")

        equity = pd.concat(oos_equity_segments)
        equity = equity[~equity.index.duplicated(keep="last")]
        all_trades = pd.concat(
            [self._run_once(bars.iloc[te0:te1], f.params).trades
             for (_, _, _, te0, te1), f in zip(self._splits(len(bars)), folds, strict=False)],
            ignore_index=True,
        ) if folds else pd.DataFrame()

        agg = compute_metrics(
            equity=equity,
            trades=all_trades,
            fees=float(sum(f.test_metrics.total_fees for f in folds)),
            slippage=float(sum(f.test_metrics.total_slippage for f in folds)),
            turnover=float(sum(f.test_metrics.turnover for f in folds)),
        )
        return WalkForwardResult(folds=folds, equity=equity, metrics=agg)
