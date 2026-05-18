from __future__ import annotations

import logging

import httpx

from algotrade.config import settings

logger = logging.getLogger(__name__)


class TelegramNotifier:
    """Fire-and-forget Telegram messaging. Silently no-ops if creds missing."""

    def __init__(self, token: str | None = None, chat_id: str | None = None):
        self.token = token or settings.telegram_bot_token
        self.chat_id = chat_id or settings.telegram_chat_id
        self.enabled = bool(self.token and self.chat_id)

    def send(self, text: str) -> bool:
        if not self.enabled:
            logger.debug("telegram disabled, would send: %s", text)
            return False
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        try:
            r = httpx.post(
                url,
                json={"chat_id": self.chat_id, "text": text, "parse_mode": "Markdown"},
                timeout=5,
            )
            r.raise_for_status()
            return True
        except httpx.HTTPError as e:
            logger.warning("telegram send failed: %s", e)
            return False

    def alert_fill(self, symbol: str, side: str, qty: float, price: float) -> None:
        self.send(f"*FILL* {symbol} {side} {qty:.6f} @ {price:.4f}")

    def alert_drawdown(self, strategy: str, dd_pct: float, threshold: float) -> None:
        self.send(f"*DD ALERT* {strategy} drawdown {dd_pct:.2%} crossed {threshold:.2%}")

    def alert_error(self, source: str, msg: str) -> None:
        self.send(f"*ERROR* `{source}`: {msg[:400]}")
