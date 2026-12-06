"""Fleet pace from acp-hub ``GET /pace``: ingest, query, rerank, chat, figure."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest
import requests

from rag import fleet_pace
from rag.config import resolve_figure_summary_llm
from rag.embeddings import resolve_embedding_provider_query_unvalidated
from rag.gateway_chat import chat_enabled
from rag.ingest_lock import IngestBusyError, ingest_slot, resolve_ingest_concurrency
from rag.novita_rerank import rerank_enabled as novita_rerank_enabled
from rag.rerank_client import rerank_enabled

PACE_URL = "https://acp-hub.test/pace"
READ_KEY = "pace-read-key-" + "r" * 32


def pace_doc(*, set_by: str | None = "captain@example.com", **levers: Any) -> dict:
    """A hub /pace document (defaults = half)."""
    base: dict[str, Any] = {
        "spawn": True,
        "maxHour": 6,
        "maxDay": 30,
        "ingest": 1,
        "query": "novita",
        "rerank": True,
        "chat": False,
        "figure": "off",
        "rateTokenPerMin": 60,
        "rateGlobalPerMin": 300,
        "pausedAgents": [],
    }
    base.update(levers)
    return {
        "pace": "custom",
        "levers": base,
        "setBy": set_by,
        "setAt": "2026-12-06T12:00:00Z",
        "note": None,
    }


class FakeResponse:
    def __init__(self, status: int, body: Any) -> None:
        self.status_code = status
        self._body = body

    def json(self) -> Any:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class Hub:
    """Records GET /pace calls and serves ``doc``."""

    def __init__(self) -> None:
        self.doc: Any = pace_doc(set_by=None)
        self.status = 200
        self.fail = False
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        if self.fail:
            raise requests.ConnectionError("down")
        return FakeResponse(self.status, self.doc)


@pytest.fixture()
def hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[Hub]:
    monkeypatch.setenv("HUB_PACE_URL", PACE_URL)
    monkeypatch.setenv("HUB_PACE_READ_KEY", READ_KEY)
    fake = Hub()
    fleet_pace.reset()
    with patch("rag.fleet_pace.requests.get", side_effect=fake.get):
        yield fake
    fleet_pace.reset()


def ring(hub: Hub, **levers: Any) -> None:
    hub.doc = pace_doc(**levers)
    assert fleet_pace.refresh() is True


# --- configuration / transport -------------------------------------------------


def test_off_without_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """No HUB_PACE_URL → no fetch, env everywhere."""
    monkeypatch.delenv("HUB_PACE_URL", raising=False)
    fleet_pace.reset()
    with patch("rag.fleet_pace.requests.get") as get:
        assert fleet_pace.levers() == {}
        assert fleet_pace.refresh() is False
    get.assert_not_called()


@pytest.mark.parametrize(
    ("url", "key", "ok"),
    [
        (PACE_URL, READ_KEY, True),
        (PACE_URL, "short", False),
        ("http://acp-hub.test/pace", READ_KEY, False),
        ("http://127.0.0.1:8080/pace", READ_KEY, True),
        ("https://user:pw@acp-hub.test/pace", READ_KEY, False),
    ],
)
def test_config_https_and_key(
    monkeypatch: pytest.MonkeyPatch, url: str, key: str, ok: bool
) -> None:
    monkeypatch.setenv("HUB_PACE_URL", url)
    monkeypatch.setenv("HUB_PACE_READ_KEY", key)
    assert (fleet_pace._config() is not None) is ok  # noqa: SLF001


def test_cache_seconds_clamped(monkeypatch: pytest.MonkeyPatch) -> None:
    for raw, want in (("", 240), ("10", 30), ("9999", 300), ("x", 240), ("120", 120)):
        monkeypatch.setenv("PACE_CACHE_SECONDS", raw)
        assert fleet_pace.cache_seconds() == want


def test_fetch_uses_read_key_no_redirects(hub: Hub) -> None:
    ring(hub)
    call = hub.calls[0]
    assert call["url"] == PACE_URL
    assert call["headers"]["Authorization"] == f"Bearer {READ_KEY}"
    assert call["allow_redirects"] is False
    assert call["timeout"] > 0


def test_background_refresh_never_blocks(hub: Hub) -> None:
    """levers() returns env at once and refreshes in a daemon thread."""
    hub.doc = pace_doc(chat=True)
    assert fleet_pace.levers() == {}  # stale/empty → env now, refresh behind
    for thread in threading.enumerate():
        if thread.name == "fleet-pace":
            thread.join(timeout=5)
    assert fleet_pace.levers()["chat"] is True
    assert len(hub.calls) == 1  # cached: no second fetch inside the TTL


def test_unrung_pace_keeps_env(hub: Hub) -> None:
    hub.doc = pace_doc(set_by=None, chat=True)
    assert fleet_pace.refresh() is True
    assert fleet_pace.levers() == {}


def test_hub_errors_keep_last_good(hub: Hub) -> None:
    ring(hub, rerank=False)
    for broken in ("fail", "500", "garbage", "badjson"):
        hub.fail = broken == "fail"
        hub.status = 500 if broken == "500" else 200
        hub.doc = (
            {"nope": 1}
            if broken == "garbage"
            else FakeResponseBody() if broken == "badjson" else hub.doc
        )
        assert fleet_pace.refresh() is False
        assert fleet_pace.lever_bool("rerank") is False


class FakeResponseBody(ValueError):
    """A body whose .json() raises (malformed JSON)."""


# --- ingest -----------------------------------------------------------------


def test_ingest_concurrency_from_pace(
    hub: Hub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_INGEST_CONCURRENCY", "1")
    ring(hub, ingest=2)
    assert resolve_ingest_concurrency() == 2
    ring(hub, ingest=99)  # out of range → env
    assert resolve_ingest_concurrency() == 1


def test_ingest_zero_refuses_new_ingest(hub: Hub) -> None:
    ring(hub, ingest=0)
    with pytest.raises(IngestBusyError) as excinfo, ingest_slot():
        pass
    assert "paused by fleet pace" in str(excinfo.value)
    assert excinfo.value.retry_after == 240

    ring(hub, ingest=1)
    with ingest_slot():
        pass


# --- query provider ----------------------------------------------------------------


def test_query_provider_applies_only_when_usable(
    hub: Hub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pace switches query embeddings only to a provider this process can run."""
    monkeypatch.setenv("EMBEDDING_PROVIDER_QUERY", "fastembed")
    monkeypatch.setenv("NOVITA_API_KEY", "nk-test")
    ring(hub, query="novita")
    assert resolve_embedding_provider_query_unvalidated() == "novita"

    for name in (
        "BGE_M3_NOVITA_API_KEY",
        "NOVITA_API_KEY",
        "OPENAI_TOKEN",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    assert resolve_embedding_provider_query_unvalidated() == "fastembed"  # no key → env

    monkeypatch.setenv("EMBEDDING_PROVIDER_QUERY", "novita")
    ring(hub, query="fastembed")
    with patch("rag.fleet_pace.importlib.util.find_spec", return_value=None):
        # Reader image: fastembed not installed → stay on env provider.
        assert resolve_embedding_provider_query_unvalidated() == "novita"
    with patch("rag.fleet_pace.importlib.util.find_spec", return_value=object()):
        assert resolve_embedding_provider_query_unvalidated() == "fastembed"

    ring(hub, query="openai")  # unknown provider → env
    assert resolve_embedding_provider_query_unvalidated() == "novita"


# --- reader switches ----------------------------------------------------------------


def test_rerank_chat_figure_follow_pace(
    hub: Hub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHAT_HELPER_RERANK", "1")
    monkeypatch.setenv("CHAT_HELPER_CHAT", "0")
    monkeypatch.setenv("FIGURE_SUMMARY_LLM", "off")
    ring(hub, rerank=False, chat=True, figure="novita")
    assert rerank_enabled() is False
    assert novita_rerank_enabled() is False
    assert chat_enabled() is True
    assert resolve_figure_summary_llm() == "novita"

    ring(hub, rerank="yes", chat=None, figure="gpt")  # wrong types → env
    assert rerank_enabled() is True
    assert chat_enabled() is False
    assert resolve_figure_summary_llm() == "off"
