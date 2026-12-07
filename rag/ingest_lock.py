"""Process-wide ingest concurrency gate.

``RAG_INGEST_CONCURRENCY`` (default 1) bounds overlapping ingest work so
peak RAM does not multiply. ``/health`` reports ``ingest_busy`` from the
in-flight count.

``RAG_INGEST_WAIT_SEC`` controls what a blocked caller does:

- unset / empty: wait ``DEFAULT_INGEST_WAIT_SEC`` (30) seconds, then busy
- ``0``: fail immediately with ``IngestBusyError`` (HTTP 429)
- positive: wait that many seconds, then ``IngestBusyError``
- negative: wait until a slot is free
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from threading import BoundedSemaphore, Lock
from typing import Any

from rag import fleet_pace

DEFAULT_INGEST_CONCURRENCY = 1
DEFAULT_INGEST_WAIT_SEC = 30.0

_state_lock = Lock()
_in_flight = 0
_semaphore: BoundedSemaphore | None = None
_semaphore_n: int | None = None


class IngestBusyError(RuntimeError):
    """Raised when the ingest semaphore cannot be acquired in time."""

    def __init__(
        self,
        message: str = "ingest busy",
        *,
        retry_after: int | None = None,
    ) -> None:
        """Record a client-facing retry hint in seconds."""
        super().__init__(message)
        self.retry_after = (
            int(DEFAULT_INGEST_WAIT_SEC) if retry_after is None else int(retry_after)
        )


def _positive_int_env(name: str, default: int) -> int:
    """Parse a positive integer environment variable."""
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
    except ValueError:
        return default
    return value if value > 0 else default


def resolve_ingest_concurrency() -> int:
    """Return max overlapping ingests.

    A rung fleet pace (``ingest`` lever, 1-4) wins; otherwise
    ``RAG_INGEST_CONCURRENCY`` (default 1). Pace ``ingest == 0`` is handled
    by :func:`ingest_slot` (refuse), not here.
    """
    paced = fleet_pace.ingest_override()
    if paced:
        return paced
    return _positive_int_env("RAG_INGEST_CONCURRENCY", DEFAULT_INGEST_CONCURRENCY)


def resolve_ingest_wait_sec() -> float | None:
    """Return acquire timeout in seconds, or ``None`` to wait forever.

    Unset / empty / invalid defaults to ``DEFAULT_INGEST_WAIT_SEC``. ``0``
    is non-blocking. Negative waits forever.
    """
    raw = os.getenv("RAG_INGEST_WAIT_SEC")
    if raw is None or not str(raw).strip():
        return DEFAULT_INGEST_WAIT_SEC
    try:
        value = float(str(raw).strip())
    except ValueError:
        return DEFAULT_INGEST_WAIT_SEC
    if value < 0:
        return None
    return value


def ingest_busy_body(exc: IngestBusyError | None = None) -> dict[str, Any]:
    """Return the structured busy payload for HTTP 429 and MCP tools."""
    retry_after = int(DEFAULT_INGEST_WAIT_SEC) if exc is None else int(exc.retry_after)
    message = "ingest busy" if exc is None else (str(exc) or "ingest busy")
    return {
        "status": "busy",
        "error": "ingest_busy",
        "retry_after": retry_after,
        "message": message,
    }


def ingest_busy() -> bool:
    """Return whether at least one ingest currently holds a slot."""
    with _state_lock:
        return _in_flight > 0


def ingest_in_flight() -> int:
    """Return how many ingest slots are currently held."""
    with _state_lock:
        return _in_flight


def reset_ingest_gate() -> None:
    """Drop the semaphore and in-flight counter (tests only)."""
    global _semaphore, _semaphore_n, _in_flight
    with _state_lock:
        _semaphore = None
        _semaphore_n = None
        _in_flight = 0


def _semaphore_for(limit: int) -> BoundedSemaphore:
    """Return the process semaphore, recreating it when the limit changes."""
    global _semaphore, _semaphore_n
    with _state_lock:
        if _semaphore is None or _semaphore_n != limit:
            _semaphore = BoundedSemaphore(limit)
            _semaphore_n = limit
        return _semaphore


@contextmanager
def ingest_slot() -> Iterator[None]:
    """Hold one ingest slot until the ``with`` block exits.

    Raises:
        IngestBusyError: When ``RAG_INGEST_WAIT_SEC`` expires without a slot.
    """
    global _in_flight
    if fleet_pace.ingest_override() == 0:
        raise IngestBusyError(
            "ingest paused by fleet pace", retry_after=fleet_pace.cache_seconds()
        )
    limit = resolve_ingest_concurrency()
    wait = resolve_ingest_wait_sec()
    semaphore = _semaphore_for(limit)
    acquired = semaphore.acquire(timeout=wait)
    if not acquired:
        if wait is None:
            retry_after = int(DEFAULT_INGEST_WAIT_SEC)
        elif wait > 0:
            retry_after = max(1, int(wait))
        else:
            retry_after = int(DEFAULT_INGEST_WAIT_SEC)
        raise IngestBusyError("ingest busy", retry_after=retry_after)
    with _state_lock:
        _in_flight += 1
    try:
        yield
    finally:
        with _state_lock:
            _in_flight = max(0, _in_flight - 1)
        semaphore.release()
