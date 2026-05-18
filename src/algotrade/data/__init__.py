from algotrade.data.base import Bar, DataSource
from algotrade.data.binance import BinanceSource
from algotrade.data.storage import BarStore
from algotrade.data.timescale import TimescaleBarStore
from algotrade.data.yahoo import YahooSource

__all__ = [
    "Bar",
    "BarStore",
    "BinanceSource",
    "DataSource",
    "TimescaleBarStore",
    "YahooSource",
]


def get_source(name: str) -> DataSource:
    name = name.lower()
    if name == "binance":
        return BinanceSource()
    if name == "yahoo":
        return YahooSource()
    raise ValueError(f"unknown data source: {name!r}")
