"""Tests for heavy-read concurrency, MCP duration logs, and ``/health`` latency."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from typing import TYPE_CHECKING, Any

import anyio
import pytest
from fastapi.testclient import TestClient

from rag.read_lock import (
    DEFAULT_FULLTEXT_READ_WAIT_SEC,
    FulltextReadBusyError,
    async_fulltext_read_slot,
    fulltext_read_slot,
    fulltext_reads_in_flight,
    reset_fulltext_read_gate,
    resolve_fulltext_read_concurrency,
    resolve_fulltext_read_wait_sec,
)
from tests.conftest import AUTH_HEADERS, patched_embeddings
from tests.test_mcp_search import _call_tool, _initialize
from tests.test_qdrant_backend import _health_payload

if TYPE_CHECKING:
    from _pytest.logging import LogCaptureFixture
    from _pytest.monkeypatch import MonkeyPatch


def _occupy_fulltext_slot() -> tuple[Thread, Event]:
    """Hold one full-text read slot on a daemon thread until the Event is set."""
    holding = Event()
    released = Event()

    def _hold() -> None:
        with fulltext_read_slot():
            holding.set()
            released.wait(timeout=8)

    worker = Thread(target=_hold, daemon=True)
    worker.start()
    assert holding.wait(timeout=2)
    return worker, released


@contextmanager
def _busy_read_client(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
    monkeypatch: MonkeyPatch,
) -> Iterator[TestClient]:
    """Hold a full-text slot and yield a TestClient with embeddings patched."""
    monkeypatch.setenv("RAG_FULLTEXT_READ_WAIT_SEC", "0")
    reset_fulltext_read_gate()
    worker, released = _occupy_fulltext_slot()
    try:
        with patched_embeddings(fake_embed):
            from rag.app import create_app

            app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
            with TestClient(app, headers=AUTH_HEADERS) as client:
                yield client
    finally:
        released.set()
        worker.join(timeout=5)
    assert fulltext_reads_in_flight() == 0


def test_fulltext_read_concurrency_default_is_one(monkeypatch: MonkeyPatch) -> None:
    """Default ``RAG_FULLTEXT_READ_CONCURRENCY`` is 1."""
    monkeypatch.delenv("RAG_FULLTEXT_READ_CONCURRENCY", raising=False)
    reset_fulltext_read_gate()
    assert resolve_fulltext_read_concurrency() == 1


def test_fulltext_read_wait_default_is_thirty_seconds(
    monkeypatch: MonkeyPatch,
) -> None:
    """Unset ``RAG_FULLTEXT_READ_WAIT_SEC`` waits 30 seconds, not forever."""
    monkeypatch.delenv("RAG_FULLTEXT_READ_WAIT_SEC", raising=False)
    reset_fulltext_read_gate()
    assert resolve_fulltext_read_wait_sec() == DEFAULT_FULLTEXT_READ_WAIT_SEC


def test_fulltext_read_wait_zero_raises_when_busy(monkeypatch: MonkeyPatch) -> None:
    """``RAG_FULLTEXT_READ_WAIT_SEC=0`` fails immediately when a slot is held."""
    monkeypatch.setenv("RAG_FULLTEXT_READ_WAIT_SEC", "0")
    reset_fulltext_read_gate()
    with fulltext_read_slot():
        assert fulltext_reads_in_flight() == 1
        try:
            with fulltext_read_slot():
                raise AssertionError("second slot should not be acquired")
        except FulltextReadBusyError as exc:
            assert "busy" in str(exc)


def test_health_reports_latency_and_fulltext_reads(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> None:
    """``GET /health`` includes latency probe fields and the read-gate counters."""
    body = _health_payload(rag_root, accnt_root, fake_embed)
    assert isinstance(body["latency_ms"], (int, float))
    assert body["latency_ms"] >= 0
    assert isinstance(body["qdrant_latency_ms"], (int, float))
    assert body["qdrant_latency_ms"] >= 0
    assert body["fulltext_reads_in_flight"] == 0
    assert body["fulltext_read_limit"] == 1


def test_health_reports_fulltext_reads_in_flight(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> None:
    """``GET /health`` shows an occupied full-text slot without taking one."""
    reset_fulltext_read_gate()
    with fulltext_read_slot():
        body = _health_payload(rag_root, accnt_root, fake_embed)
        assert body["fulltext_reads_in_flight"] == 1
        assert body["status"] == "ok"
    assert fulltext_reads_in_flight() == 0


def test_http_text_returns_429_when_fulltext_busy(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
    monkeypatch: MonkeyPatch,
) -> None:
    """HTTP full-text read returns 429 when the gate is held and wait is 0."""
    with _busy_read_client(rag_root, accnt_root, fake_embed, monkeypatch) as client:
        listed = client.get("/documents")
        text = client.get("/documents/00000000-0000-0000-0000-000000000000/text")
    assert listed.status_code == 429
    assert listed.headers.get("retry-after") == "30"
    detail = listed.json()["detail"]
    assert detail["error"] == "fulltext_read_busy"
    assert detail["status"] == "busy"
    assert text.status_code == 429
    assert text.json()["detail"]["error"] == "fulltext_read_busy"


def test_mcp_heavy_reads_return_structured_busy(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
    monkeypatch: MonkeyPatch,
) -> None:
    """MCP catalog and full-text tools return JSON busy instead of hanging."""
    with _busy_read_client(rag_root, accnt_root, fake_embed, monkeypatch) as client:
        _initialize(client)
        catalog = _call_tool(client, "list_documents", {}, call_id=2)
        text = _call_tool(client, "get_document_text", {"doc_id": "missing"}, call_id=3)
        chunks = _call_tool(
            client, "get_document_chunks", {"doc_id": "missing"}, call_id=4
        )
    for payload_text in (catalog, text, chunks):
        payload: dict[str, Any] = json.loads(payload_text)
        assert payload["error"] == "fulltext_read_busy"
        assert payload["status"] == "busy"
        assert payload["retry_after"] == 30


def test_mcp_get_document_text_logs_duration_and_size(
    client: TestClient,
    caplog: LogCaptureFixture,
) -> None:
    """``get_document_text`` logs tool name, duration_ms and response_bytes."""
    upload = client.post(
        "/upload",
        files={
            "file": (
                "probe.txt",
                b"duration log probe text",
                "text/plain",
            )
        },
    )
    assert upload.status_code == 200
    doc_id = upload.json()["doc_id"]
    _initialize(client)
    with caplog.at_level(logging.INFO, logger="rag.mcp"):
        body = _call_tool(client, "get_document_text", {"doc_id": doc_id}, call_id=2)
    assert "duration log probe text" in body
    matching = [
        record.message
        for record in caplog.records
        if "MCP tool=get_document_text" in record.message
    ]
    assert matching, caplog.text
    line = matching[-1]
    assert "duration_ms=" in line
    assert "response_bytes=" in line
    assert "ok=true" in line
    assert int(line.split("response_bytes=")[1].split()[0]) == len(body.encode("utf-8"))


def test_health_stays_fast_during_fulltext_read(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
    monkeypatch: MonkeyPatch,
) -> None:
    """``/health`` stays off-loop while a full-text MCP read holds the worker."""
    from rag.storage import RagStorage as RealStorage

    started = Event()

    def _slow_read(self: RealStorage, doc_id: str) -> str | None:
        """Hold the worker thread so health can race a full-text read."""
        started.set()
        time.sleep(0.4)
        return "held fulltext"

    monkeypatch.setattr("rag.storage.RagStorage.read_fulltext", _slow_read)

    health_ms: list[float] = []
    with patched_embeddings(fake_embed):
        from rag.app import create_app

        app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
        with TestClient(app, headers=AUTH_HEADERS) as client:

            def _probe() -> None:
                """Hit /health while get_document_text is in the worker thread."""
                assert started.wait(timeout=8)
                t0 = time.perf_counter()
                response = client.get("/health")
                health_ms.append((time.perf_counter() - t0) * 1000)
                assert response.status_code == 200
                assert "latency_ms" in response.json()

            _initialize(client)
            probe = Thread(target=_probe)
            probe.start()
            text = _call_tool(
                client,
                "get_document_text",
                {"doc_id": "held"},
                call_id=2,
            )
            probe.join(timeout=8)

    assert health_ms, "health probe did not run"
    assert health_ms[0] < 400
    assert text == "held fulltext"


@pytest.fixture()
def client(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> Iterator[TestClient]:
    """Build a TestClient with temp storage and mocked embeddings."""
    with patched_embeddings(fake_embed):
        from rag.app import create_app

        app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
        with TestClient(app, headers=AUTH_HEADERS) as test_client:
            yield test_client


def test_async_waiters_hold_no_worker_thread(monkeypatch: MonkeyPatch) -> None:
    """Queued heavy reads must not drain the thread pool that serves /health."""
    monkeypatch.setenv("RAG_FULLTEXT_READ_WAIT_SEC", "-1")
    borrowed: list[int] = []

    async def _wait() -> None:
        async with async_fulltext_read_slot():
            pass

    async def _main() -> None:
        with fulltext_read_slot():
            async with anyio.create_task_group() as group:
                for _ in range(60):
                    group.start_soon(_wait)
                await anyio.sleep(0.2)
                limiter = anyio.to_thread.current_default_thread_limiter()
                borrowed.append(limiter.borrowed_tokens)
                group.cancel_scope.cancel()

    anyio.run(_main)
    assert borrowed == [0]
    assert fulltext_reads_in_flight() == 0


def test_async_slot_timeout_and_cancel_release(monkeypatch: MonkeyPatch) -> None:
    """A timed-out or cancelled reader leaves the single slot reusable."""
    monkeypatch.setenv("RAG_FULLTEXT_READ_WAIT_SEC", "0.1")

    async def _main() -> None:
        async with async_fulltext_read_slot():
            with pytest.raises(FulltextReadBusyError):
                async with async_fulltext_read_slot():
                    pass
        with anyio.move_on_after(0.05) as scope:
            async with async_fulltext_read_slot():
                await anyio.sleep(5)
        assert scope.cancelled_caught
        assert fulltext_reads_in_flight() == 0
        async with async_fulltext_read_slot():
            assert fulltext_reads_in_flight() == 1

    anyio.run(_main)
    assert fulltext_reads_in_flight() == 0
