from algotrade.strategies.base import Signal, Strategy
from algotrade.strategies.breakout import DonchianBreakout
from algotrade.strategies.feature_based import RSIMomentum
from algotrade.strategies.mean_reversion import MeanReversion
from algotrade.strategies.momentum import Momentum
from algotrade.strategies.pairs import PairsTrading

_REGISTRY: dict[str, type[Strategy]] = {
    "momentum": Momentum,
    "mean_reversion": MeanReversion,
    "breakout": DonchianBreakout,
    "pairs": PairsTrading,
    "rsi_momentum": RSIMomentum,
}


def get_strategy(name: str, **kwargs) -> Strategy:
    if name not in _REGISTRY:
        raise ValueError(f"unknown strategy: {name!r}. options: {list(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def list_strategies() -> list[str]:
    return list(_REGISTRY)


__all__ = [
    "DonchianBreakout",
    "MeanReversion",
    "Momentum",
    "PairsTrading",
    "RSIMomentum",
    "Signal",
    "Strategy",
    "get_strategy",
    "list_strategies",
]
