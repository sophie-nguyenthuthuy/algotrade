from __future__ import annotations

from typing import Callable

from algotrade.features.base import Feature
from algotrade.features.builtins import (
    ATR,
    EMA,
    RSI,
    SMA,
    BollingerBands,
    LogReturn,
    RealizedVol,
    Return,
    ZScore,
)

_REGISTRY: dict[str, Callable[..., Feature]] = {
    "sma": SMA,
    "ema": EMA,
    "ret": Return,
    "logret": LogReturn,
    "z": ZScore,
    "rsi": RSI,
    "atr": ATR,
    "bb": BollingerBands,
    "rvol": RealizedVol,
}


def register(name: str, ctor: Callable[..., Feature]) -> None:
    _REGISTRY[name] = ctor


def build(spec: str | dict) -> Feature:
    """Construct a feature from a string ('sma:20') or dict ({'name': 'sma', 'window': 20})."""
    if isinstance(spec, str):
        name, _, args = spec.partition(":")
        kwargs: dict = {}
        if args:
            parts = args.split(",")
            for p in parts:
                k, _, v = p.partition("=")
                if not v:
                    kwargs.setdefault("_pos", []).append(_coerce(k))
                else:
                    kwargs[k] = _coerce(v)
        pos = kwargs.pop("_pos", [])
        return _REGISTRY[name](*pos, **kwargs)
    name = spec.pop("name")
    return _REGISTRY[name](**spec)


def _coerce(v: str):
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v
