"""Process-wide concurrency gate for heavy catalog and full-text reads.

``RAG_FULLTEXT_READ_CONCURRENCY`` (default 1) bounds overlapping
``list_documents`` / ``get_document_text`` / ``get_document_chunks`` work
so large JSON serialisation cannot stampede the reader. ``/health`` reports
``fulltext_reads_in_flight`` from the in-flight count.

``RAG_FULLTEXT_READ_WAIT_SEC`` controls what a blocked caller does:

- unset / empty: wait ``DEFAULT_FULLTEXT_READ_WAIT_SEC`` (30) seconds, then busy
- ``0``: fail immediately with ``FulltextReadBusyError``
- positive: wait that many seconds, then ``FulltextReadBusyError``
- negative: wait until a slot is free
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from threading import BoundedSemaphore, Lock
from typing import Any

DEFAULT_FULLTEXT_READ_CONCURRENCY = 1
DEFAULT_FULLTEXT_READ_WAIT_SEC = 30.0

_state_lock = Lock()
_in_flight = 0
_semaphore: BoundedSemaphore | None = None
_semaphore_n: int | None = None


class FulltextReadBusyError(RuntimeError):
    """Raised when the full-text read semaphore cannot be acquired in time."""

    def __init__(
        self,
        message: str = "fulltext read busy",
        *,
        retry_after: int | None = None,
    ) -> None:
        """Record a client-facing retry hint in seconds."""
        super().__init__(message)
        self.retry_after = (
            int(DEFAULT_FULLTEXT_READ_WAIT_SEC)
            if retry_after is None
            else int(retry_after)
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


def resolve_fulltext_read_concurrency() -> int:
    """Return max overlapping heavy catalog/full-text reads (default 1)."""
    return _positive_int_env(
        "RAG_FULLTEXT_READ_CONCURRENCY", DEFAULT_FULLTEXT_READ_CONCURRENCY
    )


def resolve_fulltext_read_wait_sec() -> float | None:
    """Return acquire timeout in seconds, or ``None`` to wait forever.

    Unset / empty / invalid defaults to ``DEFAULT_FULLTEXT_READ_WAIT_SEC``.
    ``0`` is non-blocking. Negative waits forever.
    """
    raw = os.getenv("RAG_FULLTEXT_READ_WAIT_SEC")
    if raw is None or not str(raw).strip():
        return DEFAULT_FULLTEXT_READ_WAIT_SEC
    try:
        value = float(str(raw).strip())
    except ValueError:
        return DEFAULT_FULLTEXT_READ_WAIT_SEC
    if value < 0:
        return None
    return value


def fulltext_read_busy_body(exc: FulltextReadBusyError | None = None) -> dict[str, Any]:
    """Return the structured busy payload for HTTP 429 and MCP tools."""
    retry_after = (
        int(DEFAULT_FULLTEXT_READ_WAIT_SEC) if exc is None else int(exc.retry_after)
    )
    message = (
        "fulltext read busy" if exc is None else (str(exc) or "fulltext read busy")
    )
    return {
        "status": "busy",
        "error": "fulltext_read_busy",
        "retry_after": retry_after,
        "message": message,
    }


def fulltext_reads_in_flight() -> int:
    """Return how many full-text read slots are currently held."""
    with _state_lock:
        return _in_flight


def reset_fulltext_read_gate() -> None:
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
def fulltext_read_slot() -> Iterator[None]:
    """Hold one full-text read slot until the ``with`` block exits.

    Raises:
        FulltextReadBusyError: When ``RAG_FULLTEXT_READ_WAIT_SEC`` expires.
    """
    global _in_flight
    limit = resolve_fulltext_read_concurrency()
    wait = resolve_fulltext_read_wait_sec()
    semaphore = _semaphore_for(limit)
    acquired = semaphore.acquire(timeout=wait)
    if not acquired:
        if wait is None:
            retry_after = int(DEFAULT_FULLTEXT_READ_WAIT_SEC)
        elif wait > 0:
            retry_after = max(1, int(wait))
        else:
            retry_after = int(DEFAULT_FULLTEXT_READ_WAIT_SEC)
        raise FulltextReadBusyError("fulltext read busy", retry_after=retry_after)
    with _state_lock:
        _in_flight += 1
    try:
        yield
    finally:
        with _state_lock:
            _in_flight = max(0, _in_flight - 1)
        semaphore.release()
