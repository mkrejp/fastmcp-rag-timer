"""MCP get_document_text / get_document_chunks paging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from tests.conftest import AUTH_HEADERS, patched_embeddings
from tests.test_mcp_search import _call_tool, _initialize

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch  # noqa: F401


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


def test_get_document_text_default_is_full_string(client: TestClient) -> None:
    """Omitted offset/limit still returns the raw fulltext string."""
    upload = client.post(
        "/upload",
        files={"file": ("note.txt", b"abcdefghij", "text/plain")},
    )
    assert upload.status_code == 200
    doc_id = str(upload.json()["doc_id"])
    _initialize(client)
    text = _call_tool(client, "get_document_text", {"doc_id": doc_id}, call_id=2)
    assert text == "abcdefghij"


def test_get_document_text_pages_by_character(client: TestClient) -> None:
    """offset/limit return a JSON window over the fulltext."""
    upload = client.post(
        "/upload",
        files={"file": ("note.txt", b"abcdefghij", "text/plain")},
    )
    assert upload.status_code == 200
    doc_id = str(upload.json()["doc_id"])
    _initialize(client)
    raw = _call_tool(
        client,
        "get_document_text",
        {"doc_id": doc_id, "offset": 2, "limit": 3},
        call_id=2,
    )
    payload: dict[str, Any] = json.loads(raw)
    assert payload["doc_id"] == doc_id
    assert payload["total_chars"] == 10
    assert payload["offset"] == 2
    assert payload["limit"] == 3
    assert payload["text"] == "cde"


def test_get_document_chunks_pages_array(client: TestClient) -> None:
    """Chunk paging keeps the unpaged JSON array as the default."""
    upload = client.post(
        "/upload",
        files={"file": ("long.txt", b"one two three four five six", "text/plain")},
    )
    assert upload.status_code == 200
    doc_id = str(upload.json()["doc_id"])
    _initialize(client)
    full = json.loads(
        _call_tool(client, "get_document_chunks", {"doc_id": doc_id}, call_id=2)
    )
    assert isinstance(full, list)
    assert len(full) >= 1
    paged = json.loads(
        _call_tool(
            client,
            "get_document_chunks",
            {"doc_id": doc_id, "offset": 0, "limit": 1},
            call_id=3,
        )
    )
    assert paged["doc_id"] == doc_id
    assert paged["total"] == len(full)
    assert paged["limit"] == 1
    assert len(paged["chunks"]) == 1
