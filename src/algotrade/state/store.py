from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class RunState:
    run_id: str
    strategy: str
    symbol: str
    cash: float
    positions: dict[str, float] = field(default_factory=dict)
    last_bar_ts: str | None = None
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    high_water: float = 0.0
    submitted_order_ids: list[str] = field(default_factory=list)
    halted: bool = False
    updated_at: str = field(default_factory=lambda: datetime.now(tz=timezone.utc).isoformat())

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str, indent=2)

    @classmethod
    def from_json(cls, s: str) -> RunState:
        return cls(**json.loads(s))


class StateStore(ABC):
    @abstractmethod
    def save(self, state: RunState) -> None:
        ...

    @abstractmethod
    def load(self, run_id: str) -> RunState | None:
        ...

    @abstractmethod
    def record_fill(self, run_id: str, fill: dict[str, Any]) -> None:
        ...

    @abstractmethod
    def has_order(self, run_id: str, client_order_id: str) -> bool:
        ...

    @abstractmethod
    def add_order(self, run_id: str, client_order_id: str) -> None:
        ...


class JSONStateStore(StateStore):
    """File-backed store — one folder per run, atomic writes via os.replace."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _run_dir(self, run_id: str) -> Path:
        d = self.root / run_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(self, state: RunState) -> None:
        state.updated_at = datetime.now(tz=timezone.utc).isoformat()
        d = self._run_dir(state.run_id)
        tmp = d / "state.json.tmp"
        tmp.write_text(state.to_json())
        tmp.replace(d / "state.json")

    def load(self, run_id: str) -> RunState | None:
        path = self.root / run_id / "state.json"
        if not path.exists():
            return None
        return RunState.from_json(path.read_text())

    def record_fill(self, run_id: str, fill: dict[str, Any]) -> None:
        line = json.dumps({"ts": datetime.now(tz=timezone.utc).isoformat(), **fill}, default=str)
        with (self._run_dir(run_id) / "fills.jsonl").open("a") as f:
            f.write(line + "\n")

    def has_order(self, run_id: str, client_order_id: str) -> bool:
        st = self.load(run_id)
        return bool(st and client_order_id in st.submitted_order_ids)

    def add_order(self, run_id: str, client_order_id: str) -> None:
        st = self.load(run_id) or RunState(run_id=run_id, strategy="", symbol="", cash=0)
        if client_order_id not in st.submitted_order_ids:
            st.submitted_order_ids.append(client_order_id)
        self.save(st)


class PostgresStateStore(StateStore):
    """Postgres-backed store via SQLAlchemy 2.x.

    Schema (auto-created):
        run_state(run_id PK, payload JSONB, updated_at)
        fills(id PK, run_id, ts, payload JSONB)
        submitted_orders(run_id, client_order_id, PRIMARY KEY (run_id, client_order_id))
    """

    def __init__(self, dsn: str):
        from sqlalchemy import create_engine, text

        self.engine = create_engine(dsn, future=True)
        with self.engine.begin() as con:
            con.execute(text("""
                CREATE TABLE IF NOT EXISTS run_state (
                    run_id     TEXT PRIMARY KEY,
                    payload    JSONB NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )"""))
            con.execute(text("""
                CREATE TABLE IF NOT EXISTS fills (
                    id      BIGSERIAL PRIMARY KEY,
                    run_id  TEXT NOT NULL,
                    ts      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    payload JSONB NOT NULL
                )"""))
            con.execute(text("""
                CREATE TABLE IF NOT EXISTS submitted_orders (
                    run_id          TEXT NOT NULL,
                    client_order_id TEXT NOT NULL,
                    submitted_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (run_id, client_order_id)
                )"""))

    def save(self, state: RunState) -> None:
        from sqlalchemy import text

        state.updated_at = datetime.now(tz=timezone.utc).isoformat()
        with self.engine.begin() as con:
            con.execute(
                text("""
                INSERT INTO run_state (run_id, payload, updated_at)
                VALUES (:rid, CAST(:p AS JSONB), NOW())
                ON CONFLICT (run_id) DO UPDATE
                  SET payload = CAST(:p AS JSONB), updated_at = NOW()
                """),
                {"rid": state.run_id, "p": state.to_json()},
            )

    def load(self, run_id: str) -> RunState | None:
        from sqlalchemy import text

        with self.engine.begin() as con:
            row = con.execute(
                text("SELECT payload::text FROM run_state WHERE run_id = :rid"),
                {"rid": run_id},
            ).first()
        return RunState.from_json(row[0]) if row else None

    def record_fill(self, run_id: str, fill: dict[str, Any]) -> None:
        from sqlalchemy import text

        with self.engine.begin() as con:
            con.execute(
                text("INSERT INTO fills (run_id, payload) VALUES (:rid, CAST(:p AS JSONB))"),
                {"rid": run_id, "p": json.dumps(fill, default=str)},
            )

    def has_order(self, run_id: str, client_order_id: str) -> bool:
        from sqlalchemy import text

        with self.engine.begin() as con:
            row = con.execute(
                text("SELECT 1 FROM submitted_orders WHERE run_id=:rid AND client_order_id=:cid"),
                {"rid": run_id, "cid": client_order_id},
            ).first()
        return row is not None

    def add_order(self, run_id: str, client_order_id: str) -> None:
        from sqlalchemy import text

        with self.engine.begin() as con:
            con.execute(
                text("""
                INSERT INTO submitted_orders (run_id, client_order_id)
                VALUES (:rid, :cid)
                ON CONFLICT DO NOTHING
                """),
                {"rid": run_id, "cid": client_order_id},
            )
