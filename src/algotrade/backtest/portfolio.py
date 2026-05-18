from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Trade:
    entry_ts: datetime
    exit_ts: datetime
    direction: int
    entry_price: float
    exit_price: float
    qty: float
    pnl: float
    fees: float


@dataclass
class Portfolio:
    cash: float
    qty: float = 0.0
    avg_price: float = 0.0
    direction: int = 0
    entry_ts: datetime | None = None
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    slippage_paid: float = 0.0
    turnover: float = 0.0
    trades: list[Trade] = field(default_factory=list)

    def equity(self, mark: float) -> float:
        return self.cash + self.qty * mark
