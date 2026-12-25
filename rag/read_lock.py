"""Process-wide concurrency gate for heavy catalog and full-text reads.

``RAG_FULLTEXT_READ_CONCURRENCY`` (default 1, at most 8) bounds overlapping
``list_documents`` / ``get_document_text`` / ``get_document_chunks`` work
so large JSON serialisation cannot stampede the reader. ``/health`` reports
``fulltext_reads_in_flight`` from the in-flight count.

Active-operation policy:

- A slot belongs to the worker thread until its work really ends. Cancelling
  the request does not stop a running thread, so it does not free the slot.
- At most ``MAX_FULLTEXT_READ_WAITERS`` callers queue; further callers get
  busy at once.
- No caller queues longer than ``MAX_FULLTEXT_READ_WAIT_SEC``.

``RAG_FULLTEXT_READ_WAIT_SEC`` controls what a blocked caller does:

- ``0``: fail immediately with ``FulltextReadBusyError``
- positive: wait that many seconds (at most 300), then
  ``FulltextReadBusyError``
- unset, empty, negative or not a finite number: wait
  ``DEFAULT_FULLTEXT_READ_WAIT_SEC`` (30) seconds, then busy
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from threading import Lock
from typing import Any, TypeVar

import anyio

DEFAULT_FULLTEXT_READ_CONCURRENCY = 1
MAX_FULLTEXT_READ_CONCURRENCY = 8
DEFAULT_FULLTEXT_READ_WAIT_SEC = 30.0
MAX_FULLTEXT_READ_WAIT_SEC = 300.0
MAX_FULLTEXT_READ_WAITERS = 64
_POLL_SEC = 0.05

_T = TypeVar("_T")

_state_lock = Lock()
_in_flight = 0
_waiting = 0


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
    value = _positive_int_env(
        "RAG_FULLTEXT_READ_CONCURRENCY", DEFAULT_FULLTEXT_READ_CONCURRENCY
    )
    return min(value, MAX_FULLTEXT_READ_CONCURRENCY)


def resolve_fulltext_read_wait_sec() -> float:
    """Return the finite acquire timeout in seconds; ``0`` is non-blocking.

    Unset, empty, unparsable, negative and non-finite values give
    ``DEFAULT_FULLTEXT_READ_WAIT_SEC``.
    """
    raw = os.getenv("RAG_FULLTEXT_READ_WAIT_SEC")
    if raw is None or not str(raw).strip():
        return DEFAULT_FULLTEXT_READ_WAIT_SEC
    try:
        value = float(str(raw).strip())
    except ValueError:
        return DEFAULT_FULLTEXT_READ_WAIT_SEC
    if not math.isfinite(value) or value < 0:
        return DEFAULT_FULLTEXT_READ_WAIT_SEC
    return min(value, MAX_FULLTEXT_READ_WAIT_SEC)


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
    """Clear the in-flight and waiter counters (tests only)."""
    global _in_flight, _waiting
    with _state_lock:
        _in_flight = 0
        _waiting = 0


def _try_acquire() -> bool:
    """Take a slot if one is free."""
    global _in_flight
    limit = resolve_fulltext_read_concurrency()
    with _state_lock:
        if _in_flight >= limit:
            return False
        _in_flight += 1
        return True


def _release() -> None:
    """Give back one slot."""
    global _in_flight
    with _state_lock:
        _in_flight = max(0, _in_flight - 1)


def _busy_error(wait: float) -> FulltextReadBusyError:
    """Build the busy error with a retry hint derived from ``wait``."""
    if wait > 0:
        retry_after = max(1, int(wait))
    else:
        retry_after = int(DEFAULT_FULLTEXT_READ_WAIT_SEC)
    return FulltextReadBusyError("fulltext read busy", retry_after=retry_after)


@contextmanager
def _queued(wait: float) -> Iterator[None]:
    """Count one waiting caller, refusing it when the queue is full."""
    global _waiting
    with _state_lock:
        if _waiting >= MAX_FULLTEXT_READ_WAITERS:
            raise _busy_error(wait)
        _waiting += 1
    try:
        yield
    finally:
        with _state_lock:
            _waiting = max(0, _waiting - 1)


def _acquire_blocking() -> None:
    """Take a slot, blocking the calling thread while waiting."""
    if _try_acquire():
        return
    wait = resolve_fulltext_read_wait_sec()
    deadline = time.monotonic() + wait
    with _queued(wait):
        while time.monotonic() < deadline:
            time.sleep(_POLL_SEC)
            if _try_acquire():
                return
    raise _busy_error(wait)


async def _acquire_async() -> None:
    """Take a slot, waiting on the event loop."""
    if _try_acquire():
        return
    wait = resolve_fulltext_read_wait_sec()
    deadline = time.monotonic() + wait
    with _queued(wait):
        while time.monotonic() < deadline:
            await anyio.sleep(_POLL_SEC)
            if _try_acquire():
                return
    raise _busy_error(wait)


@contextmanager
def fulltext_read_slot() -> Iterator[None]:
    """Hold one full-text read slot until the ``with`` block exits.

    Blocks the calling thread while waiting; request handlers use
    ``run_heavy_read`` instead.

    Raises:
        FulltextReadBusyError: When the queue is full or the wait expires.
    """
    _acquire_blocking()
    try:
        yield
    finally:
        _release()


@asynccontextmanager
async def async_fulltext_read_slot() -> AsyncIterator[None]:
    """Hold one full-text read slot for work that stays on the event loop.

    Do not dispatch a worker thread inside this block: cancellation would free
    the slot while the thread still runs. Use ``run_heavy_read`` for that.

    Raises:
        FulltextReadBusyError: When the queue is full or the wait expires.
    """
    await _acquire_async()
    try:
        yield
    finally:
        _release()


async def run_heavy_read(fn: Callable[[], _T]) -> _T:
    """Run ``fn`` in a worker thread that owns one slot until ``fn`` returns.

    A blocked caller holds no worker thread, so a burst of heavy reads cannot
    exhaust the pool that serves ``/health``. Cancelling the caller never frees
    the slot of a running ``fn``. If ``fn`` has not started yet, the slot is
    freed and ``fn`` does not run.

    Raises:
        FulltextReadBusyError: When the queue is full or the wait expires.
    """
    await _acquire_async()
    owner = Lock()
    claimed = False

    def _claim() -> bool:
        """Let exactly one side, worker or caller, take over the slot."""
        nonlocal claimed
        with owner:
            if claimed:
                return False
            claimed = True
            return True

    def _work() -> _T | None:
        if not _claim():
            return None
        try:
            return fn()
        finally:
            _release()

    try:
        return await anyio.to_thread.run_sync(_work)  # type: ignore[return-value]
    finally:
        if _claim():
            _release()
