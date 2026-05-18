from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, start_http_server

from algotrade.config import settings


class MetricsServer:
    """Prometheus client. Call `start()` once at process boot."""

    def __init__(self, port: int | None = None):
        self.port = port or settings.prometheus_port
        self.equity = Gauge("algotrade_equity", "Account equity (quote ccy)", ["strategy"])
        self.pnl_total = Gauge("algotrade_pnl_total", "Realized + unrealized PnL", ["strategy"])
        self.open_positions = Gauge("algotrade_open_positions", "Number of open positions", ["strategy"])
        self.fills_total = Counter("algotrade_fills_total", "Total filled orders", ["strategy", "side"])
        self.errors_total = Counter("algotrade_errors_total", "Errors by source", ["source"])
        self.order_latency = Histogram(
            "algotrade_order_latency_seconds",
            "Order submit → ack latency",
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
        )
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        start_http_server(self.port)
        self._started = True
