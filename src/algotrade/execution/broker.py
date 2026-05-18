from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


@dataclass
class Order:
    symbol: str
    side: OrderSide
    qty: float
    type: OrderType = OrderType.MARKET
    limit_price: float | None = None
    id: str = field(default_factory=lambda: uuid4().hex)
    client_order_id: str | None = None
    ts: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    status: str = "NEW"
    filled_qty: float = 0.0
    avg_fill_price: float = 0.0


class Broker(ABC):
    @abstractmethod
    def submit(self, order: Order) -> Order:
        ...

    @abstractmethod
    def cancel(self, order_id: str) -> None:
        ...

    @abstractmethod
    def positions(self) -> dict[str, float]:
        ...

    @abstractmethod
    def equity(self) -> float:
        ...
