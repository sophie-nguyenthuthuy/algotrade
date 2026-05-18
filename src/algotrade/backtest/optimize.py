from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from algotrade.backtest.engine import BacktestEngine
from algotrade.backtest.execution import CostModel
from algotrade.backtest.metrics import Metrics
from algotrade.strategies.base import Strategy


@dataclass
class OptimizeResult:
    best_params: dict
    best_score: float
    best_metrics: Metrics
    trials: pd.DataFrame


def _resolve_space(trial, space: dict) -> dict:
    """Translate a declarative search space into trial.suggest_* calls.

    space format examples:
        {"fast": {"type": "int", "low": 5, "high": 50}}
        {"slow": {"type": "int", "low": 30, "high": 200, "step": 10}}
        {"entry_z": {"type": "float", "low": 0.5, "high": 3.0}}
        {"allow_short": {"type": "categorical", "choices": [True, False]}}
    """
    params: dict = {}
    for name, cfg in space.items():
        kind = cfg["type"]
        if kind == "int":
            params[name] = trial.suggest_int(
                name, cfg["low"], cfg["high"], step=cfg.get("step", 1)
            )
        elif kind == "float":
            params[name] = trial.suggest_float(
                name, cfg["low"], cfg["high"], log=cfg.get("log", False)
            )
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, cfg["choices"])
        else:
            raise ValueError(f"unknown space type: {kind}")
    return params


class Optimizer:
    """Optuna-backed strategy parameter search.

    Compared to grid search: handles continuous / mixed spaces natively,
    explores efficiently with TPE, prunes early on bad trials. Pass
    `constraint` to reject infeasible combos (e.g. fast >= slow).
    """

    def __init__(
        self,
        strategy_cls: type[Strategy],
        space: dict,
        n_trials: int = 50,
        score: Callable[[Metrics], float] = lambda m: m.sharpe,
        cost_model: CostModel | None = None,
        initial_cash: float = 10_000.0,
        constraint: Callable[[dict], bool] | None = None,
        direction: str = "maximize",
        seed: int = 42,
    ):
        self.strategy_cls = strategy_cls
        self.space = space
        self.n_trials = int(n_trials)
        self.score = score
        self.cost = cost_model or CostModel()
        self.initial_cash = float(initial_cash)
        self.constraint = constraint
        self.direction = direction
        self.seed = int(seed)

    def run(self, bars: pd.DataFrame) -> OptimizeResult:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        engine = BacktestEngine(cost_model=self.cost, initial_cash=self.initial_cash)
        best_metrics: dict[int, Metrics] = {}

        def objective(trial):
            params = _resolve_space(trial, self.space)
            if self.constraint and not self.constraint(params):
                raise optuna.TrialPruned()
            try:
                result = engine.run(bars, self.strategy_cls(**params))
            except Exception:
                raise optuna.TrialPruned() from None
            best_metrics[trial.number] = result.metrics
            return self.score(result.metrics)

        study = optuna.create_study(
            direction=self.direction,
            sampler=optuna.samplers.TPESampler(seed=self.seed),
        )
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        trials_df = study.trials_dataframe(attrs=("number", "value", "params", "state"))
        best = study.best_trial
        return OptimizeResult(
            best_params=best.params,
            best_score=float(best.value),
            best_metrics=best_metrics[best.number],
            trials=trials_df,
        )
