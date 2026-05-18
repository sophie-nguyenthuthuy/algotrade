from algotrade.backtest import CostModel, Optimizer
from algotrade.strategies import Momentum


def test_optimizer_finds_reasonable_params(trending_bars):
    space = {
        "fast": {"type": "int", "low": 5, "high": 20},
        "slow": {"type": "int", "low": 30, "high": 80},
    }
    opt = Optimizer(
        strategy_cls=Momentum, space=space, n_trials=12,
        cost_model=CostModel(0, 0),
        constraint=lambda p: p["fast"] < p["slow"],
        seed=42,
    )
    r = opt.run(trending_bars)
    assert r.best_params["fast"] < r.best_params["slow"]
    assert r.best_metrics is not None
    assert len(r.trials) >= 1


def test_optimizer_categorical():
    """Ensure categorical params translate correctly."""
    from algotrade.backtest.optimize import _resolve_space

    class FakeTrial:
        def suggest_int(self, n, lo, hi, step=1):
            return lo
        def suggest_float(self, n, lo, hi, log=False):
            return lo
        def suggest_categorical(self, n, choices):
            return choices[0]

    params = _resolve_space(FakeTrial(), {
        "x": {"type": "int", "low": 1, "high": 10},
        "y": {"type": "float", "low": 0.1, "high": 1.0},
        "z": {"type": "categorical", "choices": [True, False]},
    })
    assert params == {"x": 1, "y": 0.1, "z": True}
