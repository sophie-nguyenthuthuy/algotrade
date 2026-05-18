from __future__ import annotations

import signal
import threading
from pathlib import Path


class KillSwitch:
    """File-or-signal-based kill switch.

    Active if either:
      • the sentinel file at `path` exists (operator can `touch` it remotely), or
      • SIGTERM/SIGINT has been received (clean shutdown).

    Live runners should call `.engaged()` before every order submission and
    flatten positions on transition False → True.
    """

    def __init__(self, path: str | Path = "./KILL"):
        self.path = Path(path)
        self._signaled = threading.Event()
        self._install_handlers()

    def _install_handlers(self) -> None:
        def _handler(signum, frame):  # noqa: ARG001
            self._signaled.set()
        try:
            signal.signal(signal.SIGTERM, _handler)
            signal.signal(signal.SIGINT, _handler)
        except (ValueError, AttributeError):
            pass  # not in main thread / unsupported platform

    def engaged(self) -> bool:
        return self._signaled.is_set() or self.path.exists()

    def engage(self) -> None:
        self.path.touch()

    def reset(self) -> None:
        self._signaled.clear()
        if self.path.exists():
            self.path.unlink()
