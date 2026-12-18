"""Shared rate windows, monthly spend and cooldowns for InferenceBay.

Ingest runs in separate worker processes, so in-memory counters would let each
worker use the full provider limit. This SQLite file under ``RAG_DATA_ROOT`` is
shared by every process on the volume. It does not span hosts: give each extra
ingester host its own provider token, or divide the limits between them.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from rag.config import resolve_rag_data_root

WINDOW_SECONDS = 60.0
MAX_SLOT_WAIT_SECONDS = 300.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (provider TEXT, model TEXT, at REAL);
CREATE INDEX IF NOT EXISTS calls_at ON calls (provider, model, at);
CREATE TABLE IF NOT EXISTS spend (
  provider TEXT, month TEXT, amount REAL NOT NULL DEFAULT 0,
  calls INTEGER NOT NULL DEFAULT 0, tokens_in INTEGER NOT NULL DEFAULT 0,
  tokens_out INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (provider, month));
CREATE TABLE IF NOT EXISTS cooldown (
  provider TEXT PRIMARY KEY, until REAL, reason TEXT);
"""


class BayError(Exception):
    """A provider could not serve a request; ``code`` is safe to log."""

    def __init__(self, code: str) -> None:
        """Keep the short error code."""
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Ticket:
    """A granted request slot with its reserved spend."""

    provider: str
    month: str
    reserved: float


def current_month() -> str:
    """Return the UTC month as ``YYYY-MM``."""
    return datetime.now(timezone.utc).strftime("%Y-%m")


class Ledger:
    """Cross-process counters in one SQLite file."""

    def __init__(self, path: Path | str) -> None:
        """Bind the database path; the file is created on first use."""
        self.path = Path(path)

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """Run one exclusive write transaction. A broken ledger blocks spending."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            try:
                conn.executescript(_SCHEMA)
                conn.execute("BEGIN IMMEDIATE")
                try:
                    yield conn
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise
                conn.execute("COMMIT")
            finally:
                conn.close()
        except (sqlite3.Error, OSError):
            raise BayError("ledger_unavailable") from None

    def acquire(
        self,
        provider: str,
        model: str,
        *,
        rpm: int | None,
        reserve: float,
        cap: float | None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Ticket:
        """Wait for a rate slot and reserve spend, or raise :class:`BayError`."""
        deadline = time.monotonic() + MAX_SLOT_WAIT_SECONDS
        while True:
            wait = 0.0
            with self._tx() as conn:
                now = time.time()
                row = conn.execute(
                    "SELECT reason FROM cooldown WHERE provider = ? AND until > ?",
                    (provider, now),
                ).fetchone()
                if row:
                    raise BayError(f"cooldown_{row[0]}")
                month = current_month()
                if cap is not None:
                    spent = conn.execute(
                        "SELECT amount FROM spend WHERE provider = ? AND month = ?",
                        (provider, month),
                    ).fetchone()
                    if (spent[0] if spent else 0.0) + reserve > cap:
                        raise BayError("monthly_cap")
                if rpm is not None:
                    if rpm <= 0:
                        raise BayError("rate_limit_zero")
                    conn.execute(
                        "DELETE FROM calls WHERE at <= ? OR at > ?",
                        (now - WINDOW_SECONDS, now + WINDOW_SECONDS),
                    )
                    recent = conn.execute(
                        "SELECT at FROM calls WHERE provider = ? AND model = ? "
                        "ORDER BY at DESC LIMIT 1 OFFSET ?",
                        (provider, model, rpm - 1),
                    ).fetchone()
                    if recent:
                        wait = max(0.05, recent[0] + WINDOW_SECONDS - now)
                if not wait:
                    if rpm is not None:
                        conn.execute(
                            "INSERT INTO calls VALUES (?, ?, ?)", (provider, model, now)
                        )
                    conn.execute(
                        "INSERT INTO spend (provider, month, amount, calls) "
                        "VALUES (?, ?, ?, 1) ON CONFLICT (provider, month) DO UPDATE "
                        "SET amount = amount + excluded.amount, calls = calls + 1",
                        (provider, month, reserve),
                    )
                    return Ticket(provider, month, reserve)
            if time.monotonic() + wait > deadline:
                raise BayError("rate_limit_wait")
            sleep(wait)

    def settle(
        self, ticket: Ticket, actual: float, tokens_in: int = 0, tokens_out: int = 0
    ) -> None:
        """Replace a reservation with the actual cost."""
        with self._tx() as conn:
            conn.execute(
                "UPDATE spend SET amount = MAX(0, amount + ?), "
                "tokens_in = tokens_in + ?, tokens_out = tokens_out + ? "
                "WHERE provider = ? AND month = ?",
                (
                    actual - ticket.reserved,
                    tokens_in,
                    tokens_out,
                    ticket.provider,
                    ticket.month,
                ),
            )

    def cool_down(self, provider: str, seconds: float, reason: str) -> None:
        """Stop every worker from calling ``provider`` for ``seconds``."""
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cooldown VALUES (?, ?, ?)",
                (provider, time.time() + seconds, reason),
            )

    def report(self) -> list[dict[str, Any]]:
        """Return this month's spend per provider, with any active cooldown."""
        with self._tx() as conn:
            spend = conn.execute(
                "SELECT provider, amount, calls, tokens_in, tokens_out FROM spend "
                "WHERE month = ? ORDER BY provider",
                (current_month(),),
            ).fetchall()
            cooling = dict(
                conn.execute(
                    "SELECT provider, reason FROM cooldown WHERE until > ?",
                    (time.time(),),
                ).fetchall()
            )
        return [
            {
                "provider": name,
                "spent": round(amount, 6),
                "calls": calls,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cooldown": cooling.get(name),
            }
            for name, amount, calls, tokens_in, tokens_out in spend
        ]


def default_ledger() -> Ledger:
    """Return the ledger on the RAG data volume."""
    return Ledger(Path(resolve_rag_data_root()) / "inference" / "ledger.sqlite3")
