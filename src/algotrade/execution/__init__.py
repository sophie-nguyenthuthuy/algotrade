from algotrade.execution.broker import Broker, Order, OrderSide, OrderType
from algotrade.execution.live_paper import LivePaperTrader
from algotrade.execution.paper import PaperBroker

__all__ = [
    "Broker", "LivePaperTrader", "Order", "OrderSide", "OrderType", "PaperBroker",
]


def get_alpaca(**kwargs):
    """Lazy alpaca constructor — keeps alpaca-py optional at import time."""
    from algotrade.execution.alpaca import AlpacaBroker
    return AlpacaBroker(**kwargs)
