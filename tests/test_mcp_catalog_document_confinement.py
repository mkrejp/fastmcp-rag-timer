"""Full authenticated reader endpoint checks using only synthetic temp files."""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi.testclient import TestClient

from tests.test_catalog_document_confinement import DOC, OTHER, TEXT, write_fixture
from tests.test_mcp_search import _call_tool, _initialize, client  # noqa: F401


def test_reader_entrypoints_confine_document_id(
    client: TestClient, rag_root: Path  # noqa: F811
) -> None:
    """No traversal, uncatalogued records, symlink reads or changed success shape."""
    directory = write_fixture(rag_root)
    write_fixture(rag_root, OTHER, catalog=False)
    outside = rag_root.parent / "outside"
    outside.mkdir()
    (outside / "fulltext.txt").write_text("outside fixture", encoding="utf-8")
    (outside / "chunks.json").write_text("[]", encoding="utf-8")
    _initialize(client)
    assert _call_tool(client, "get_document_text", {"doc_id": DOC}) == TEXT
    chunks = json.loads(
        _call_tool(client, "get_document_chunks", {"doc_id": DOC}, call_id=3)
    )
    assert chunks[0]["text"] == TEXT and chunks[0]["page"] == 0
    response = client.get(f"/documents/{DOC}/text")
    assert response.status_code == 200
    assert response.json() == {"doc_id": DOC, "filename": "fixture.txt", "text": TEXT}
    for i, bad in enumerate(
        (OTHER, str(outside), "../../outside", DOC.upper()), start=10
    ):
        assert (
            _call_tool(client, "get_document_text", {"doc_id": bad}, call_id=i)
            == "Document not found."
        )
        assert (
            _call_tool(client, "get_document_chunks", {"doc_id": bad}, call_id=i + 10)
            == "Document chunks not found."
        )
    missing = client.get(f"/documents/{OTHER}/text")
    assert missing.status_code == 404
    assert missing.json() == {"detail": "Document text not found"}
    (directory / "fulltext.txt").unlink()
    (directory / "fulltext.txt").symlink_to(outside / "fulltext.txt")
    assert (
        _call_tool(client, "get_document_text", {"doc_id": DOC}, call_id=30)
        == "Document not found."
    )
    assert (
        _call_tool(client, "get_document_chunks", {"doc_id": DOC}, call_id=31)
        == "Document chunks not found."
    )
    response = client.get(f"/documents/{DOC}/text")
    assert response.status_code == 404
    assert response.json() == missing.json()

    # A local publication mistake must not turn a stored artifact into a
    # cross-root hard link or ambiguous JSON record.
    text_path = directory / "fulltext.txt"
    text_path.unlink()
    text_path.write_text(TEXT, encoding="utf-8")
    alias = outside / "linked.txt"
    os.link(text_path, alias)
    try:
        assert (
            _call_tool(client, "get_document_text", {"doc_id": DOC}, call_id=32)
            == "Document not found."
        )
        assert client.get(f"/documents/{DOC}/text").json() == missing.json()
    finally:
        alias.unlink()
    (directory / "chunks.json").write_text('[{"page": 1, "page": 0}]', encoding="utf-8")
    assert (
        _call_tool(client, "get_document_chunks", {"doc_id": DOC}, call_id=33)
        == "Document chunks not found."
    )
