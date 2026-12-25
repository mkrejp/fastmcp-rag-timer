"""Load-only bearer ``RAG_LOAD_TOKEN``: may add and read documents, nothing else."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from _pytest.monkeypatch import MonkeyPatch
from fastapi.testclient import TestClient

from rag.auth import classify_mcp_bearer
from rag.config import resolve_load_token
from rag.node_info import MCP_WRITE_TOOLS
from rag.routes import router
from tests.conftest import AUTH_HEADERS, TEST_MCP_TOKEN, patched_embeddings

TEST_LOAD_TOKEN = "test-load-only"
LOAD_HEADERS = {"Authorization": f"Bearer {TEST_LOAD_TOKEN}"}
READ_HEADERS = {"Authorization": "Bearer test-read-only"}
MCP_HEADERS = {
    **LOAD_HEADERS,
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
    "Host": "localhost:8080",
}

# Every mutating route the load-only token may use. A new one must be added on purpose.
LOAD_ROUTES = {
    ("POST", "/upload"),
    ("POST", "/upload/init"),
    ("PUT", "/upload/{upload_id}/chunks/{index}"),
    ("POST", "/upload/{upload_id}/complete"),
    ("DELETE", "/upload/{upload_id}"),
}
CLOSED_ROUTES = sorted(
    (method, route.path)
    for route in router.routes
    for method in getattr(route, "methods", set()) & {"POST", "PUT", "PATCH", "DELETE"}
    if (method, route.path) not in LOAD_ROUTES
)


@pytest.fixture()
def client(
    monkeypatch: MonkeyPatch,
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> Iterator[TestClient]:
    """App with distinct write, load-only and read-only tokens."""
    monkeypatch.setenv("MCP_API_TOKEN", TEST_MCP_TOKEN)
    monkeypatch.setenv("RAG_API_TOKEN", "test-rag-api")
    monkeypatch.setenv("RAG_LOAD_TOKEN", TEST_LOAD_TOKEN)
    monkeypatch.setenv("MCP_READ_TOKEN", "test-read-only")
    monkeypatch.setenv("RAG_UPLOAD_MEDIA_DEPRECATED", "0")
    with patched_embeddings(fake_embed):
        from rag.app import create_app

        app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
        with TestClient(app, base_url="http://localhost:8080") as test_client:
            yield test_client


def _upload(client: TestClient, headers: dict[str, str], data: bytes) -> str:
    """Upload one text document and return its id."""
    response = client.post(
        "/upload", headers=headers, files={"file": ("note.txt", data, "text/plain")}
    )
    assert response.status_code == 200, response.text
    return str(response.json()["doc_id"])


def test_unset_or_blank_token_is_off(monkeypatch: MonkeyPatch) -> None:
    """Without a value the load-only role does not exist."""
    monkeypatch.delenv("RAG_LOAD_TOKEN", raising=False)
    assert resolve_load_token() is None
    monkeypatch.setenv("RAG_LOAD_TOKEN", "  ")
    assert resolve_load_token() is None
    assert classify_mcp_bearer("Bearer ") is None


def test_write_token_wins_over_the_same_load_token(monkeypatch: MonkeyPatch) -> None:
    """A load token that equals the write token does not take rights away."""
    monkeypatch.setenv("MCP_API_TOKEN", TEST_MCP_TOKEN)
    monkeypatch.setenv("RAG_LOAD_TOKEN", TEST_MCP_TOKEN)
    assert classify_mcp_bearer(f"Bearer {TEST_MCP_TOKEN}") == "write"


def test_load_token_adds_and_reads(client: TestClient) -> None:
    """Upload, catalog, metadata, text and versions are open."""
    doc_id = _upload(client, LOAD_HEADERS, b"harmless note")
    listed = client.get("/documents", headers=LOAD_HEADERS)
    assert [d["doc_id"] for d in listed.json()["documents"]] == [doc_id]
    for path in ("", "/text", "/versions"):
        response = client.get(f"/documents/{doc_id}{path}", headers=LOAD_HEADERS)
        assert response.status_code == 200


def test_same_file_again_changes_nothing(client: TestClient) -> None:
    """A repeated upload returns the stored document, with its metadata as it was."""
    doc_id = _upload(client, AUTH_HEADERS, b"stored before")
    before = client.get(f"/documents/{doc_id}", headers=AUTH_HEADERS).json()
    again = client.post(
        "/upload",
        headers=LOAD_HEADERS,
        files={"file": ("other.txt", b"stored before", "text/plain")},
        data={"metadata": json.dumps({"title": "changed"})},
    )
    assert again.json()["doc_id"] == doc_id
    assert client.get(f"/documents/{doc_id}", headers=AUTH_HEADERS).json() == before


def test_load_token_uploads_in_parts(client: TestClient) -> None:
    """The whole chunked flow works, and an unfinished session can be dropped."""
    data = b"a longer document in parts"
    body = {
        "filename": "parts.txt",
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    started = client.post("/upload/init", headers=LOAD_HEADERS, json=body)
    assert started.status_code == 200, started.text
    url = f"/upload/{started.json()['upload_id']}"
    sent = client.put(f"{url}/chunks/0", headers=LOAD_HEADERS, content=data)
    assert sent.status_code == 200
    assert client.get(url, headers=LOAD_HEADERS).json()["complete"] is True
    done = client.post(f"{url}/complete", headers=LOAD_HEADERS)
    assert done.status_code == 200, done.text
    second = client.post("/upload/init", headers=LOAD_HEADERS, json=body).json()
    dropped = client.delete(f"/upload/{second['upload_id']}", headers=LOAD_HEADERS)
    assert dropped.status_code == 204


@pytest.mark.parametrize(("method", "path"), CLOSED_ROUTES)
def test_every_other_mutating_route_is_closed(
    client: TestClient, method: str, path: str
) -> None:
    """No route that changes or deletes stored data accepts the load-only token."""
    doc_id = _upload(client, AUTH_HEADERS, b"must stay")
    before = client.get(f"/documents/{doc_id}", headers=AUTH_HEADERS).json()
    url = path.replace("{doc_id}", doc_id).replace("{", "").replace("}", "")
    kwargs: dict[str, object] = {"json": {"url": "https://example.com/a.json"}}
    if path.startswith("/upload"):
        kwargs = {"files": {"file": ("x.pdf", b"x", "application/pdf")}}
    response = client.request(method, url, headers=LOAD_HEADERS, **kwargs)
    assert response.status_code in {401, 403}, response.text
    assert client.get(f"/documents/{doc_id}", headers=AUTH_HEADERS).json() == before


def test_refusal_names_the_reason_without_the_token(client: TestClient) -> None:
    """403 tells the agent that the key works but does not reach this far."""
    doc_id = _upload(client, LOAD_HEADERS, b"stays")
    response = client.delete(f"/documents/{doc_id}", headers=LOAD_HEADERS)
    assert response.status_code == 403
    assert "Load-only token" in response.json()["detail"]
    assert TEST_LOAD_TOKEN not in response.text


@pytest.mark.parametrize("tool", sorted(MCP_WRITE_TOOLS))
def test_mcp_write_tools_are_closed(client: TestClient, tool: str) -> None:
    """``/mcp`` treats the load-only token as read-only."""
    call = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": {}},
    }
    response = client.post("/mcp/", headers=MCP_HEADERS, json=call)
    assert response.status_code == 403


def test_read_token_still_cannot_upload(client: TestClient) -> None:
    """The new role does not widen ``MCP_READ_TOKEN``."""
    response = client.post(
        "/upload", headers=READ_HEADERS, files={"file": ("n.txt", b"n", "text/plain")}
    )
    assert response.status_code == 401
