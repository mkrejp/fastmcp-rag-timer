"""get_document_chunks: one-pass geo fallback and off-event-loop execution."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from rag.geo_index import (
    compact_document_geo_fallback,
    document_geo_fallback,
    enrich_document_chunks,
)
from rag.geo_refined import _fold_geo_text, attach_preferred_geo
from rag.search_hits import attach_source_url_and_page
from rag.storage import RagStorage
from tests.conftest import AUTH_HEADERS, patched_embeddings
from tests.test_mcp_search import _call_tool, _initialize

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch

DOC_ID = "42345678-1234-4234-8234-123456789abc"
LABELED_LAT = 49.195220
LABELED_LON = 16.607960
CHUNK_OWN_LAT = 50.0755
CHUNK_OWN_LON = 14.4378
LARGE_CHUNK_COUNT = 240
CHUNK_CHARS = 900


def _labeled_header() -> str:
    """Return the document-level Souradnice line used as geo fallback."""
    return f"Souřadnice: {LABELED_LAT:.6f}, {LABELED_LON:.6f}\n"


def _chunk_body(index: int) -> str:
    """Return filler text for one chunk without its own coordinates."""
    return (f"Praha Art Nouveau chunk {index:04d} facade ornament. " * 20)[:CHUNK_CHARS]


def _build_large_document(storage: RagStorage) -> tuple[str, list[dict[str, Any]]]:
    """Write a large processed document and return ``(fulltext, chunks)``."""
    chunks: list[dict[str, Any]] = []
    parts: list[str] = [_labeled_header()]
    for index in range(LARGE_CHUNK_COUNT):
        text = _chunk_body(index)
        chunk: dict[str, Any] = {
            "index": index,
            "text": text,
            "page": index // 10,
        }
        if index == 7:
            chunk["lat"] = CHUNK_OWN_LAT
            chunk["lon"] = CHUNK_OWN_LON
        chunks.append(chunk)
        parts.append(text)
    fulltext = "\n".join(parts)
    digest = hashlib.sha256(fulltext.encode("utf-8")).hexdigest()
    storage.write_processed(
        doc_id=DOC_ID,
        filename="large.txt",
        mime="text/plain",
        sha256=digest,
        fulltext=fulltext,
        chunks=chunks,
    )
    meta = storage.read_meta(DOC_ID)
    assert meta is not None
    meta.extra["source_url"] = "https://example.test/kramerius/large"
    storage.write_meta(meta)
    return fulltext, chunks


def _naive_enrich(
    storage: RagStorage, doc_id: str, chunks: list[dict[str, Any]]
) -> list[Any]:
    """Reproduce the previous per-chunk fulltext scan for a result comparison."""
    fallback = document_geo_fallback(storage, doc_id)
    items: list[Any] = []
    for chunk in chunks:
        item = attach_preferred_geo(dict(chunk), fallback=fallback)
        attach_source_url_and_page(item, chunk, document_fallback=fallback)
        items.append(item)
    return items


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


def test_compact_fallback_scans_fulltext_once(
    rag_storage: RagStorage,
) -> None:
    """Document-level coordinates must be recovered without keeping fulltext."""
    fulltext, chunks = _build_large_document(rag_storage)
    compact = compact_document_geo_fallback(rag_storage, DOC_ID)
    assert compact is not None
    assert "fulltext" not in compact
    assert compact["lat"] == pytest.approx(LABELED_LAT)
    assert compact["lon"] == pytest.approx(LABELED_LON)
    assert compact["source_url"] == "https://example.test/kramerius/large"

    fold_lengths: list[int] = []

    def _spy(text: str) -> str:
        """Record lengths of strings folded while attaching geo."""
        fold_lengths.append(len(text))
        return _fold_geo_text(text)

    with patch("rag.geo_refined._fold_geo_text", side_effect=_spy):
        items = enrich_document_chunks(rag_storage, DOC_ID, chunks)

    fulltext_folds = [length for length in fold_lengths if length == len(fulltext)]
    assert len(fulltext_folds) == 1
    assert len(items) == LARGE_CHUNK_COUNT
    assert items[0]["geo_source"] == "original"
    assert items[0]["lat"] == pytest.approx(LABELED_LAT)
    assert items[0]["source_url"] == "https://example.test/kramerius/large"
    assert items[7]["lat"] == pytest.approx(CHUNK_OWN_LAT)
    assert items[7]["lon"] == pytest.approx(CHUNK_OWN_LON)
    assert items[7]["geo_source"] == "original"


def test_enrich_matches_naive_fulltext_scan(rag_storage: RagStorage) -> None:
    """One-pass compact fallback must match the previous per-chunk results."""
    _fulltext, chunks = _build_large_document(rag_storage)
    expected = _naive_enrich(rag_storage, DOC_ID, chunks)
    got = enrich_document_chunks(rag_storage, DOC_ID, chunks)
    assert got == expected


def _write_document_metadata_coords(
    storage: RagStorage,
    *,
    lat: float | None,
    lon: float | None,
) -> None:
    """Store incomplete or unusable document-level lat/lon on ``DOC_ID``."""
    meta = storage.read_meta(DOC_ID)
    assert meta is not None
    meta.lat = lat
    meta.lon = lon
    storage.write_meta(meta)


@pytest.mark.parametrize(
    ("meta_lat", "meta_lon"),
    [
        (50.0, None),
        (950.0, 14.0),
    ],
)
def test_incomplete_or_unusable_metadata_coords_match_naive_scan(
    rag_storage: RagStorage,
    meta_lat: float | None,
    meta_lon: float | None,
) -> None:
    """Bad metadata lat/lon must not mix with Souradnice recovered from text.

    Incomplete ``lat`` without ``lon`` used to keep 50.0 and take lon from the
    labeled pair (a wrong point). Out-of-range ``lat=950`` used to hide the
    labeled pair entirely. Both must match the old per-chunk fulltext scan:
    49.19522, 16.60796.
    """
    _fulltext, chunks = _build_large_document(rag_storage)
    _write_document_metadata_coords(rag_storage, lat=meta_lat, lon=meta_lon)
    compact = compact_document_geo_fallback(rag_storage, DOC_ID)
    assert compact is not None
    assert compact["lat"] == pytest.approx(LABELED_LAT)
    assert compact["lon"] == pytest.approx(LABELED_LON)
    expected = _naive_enrich(rag_storage, DOC_ID, chunks)
    got = enrich_document_chunks(rag_storage, DOC_ID, chunks)
    assert got == expected
    assert got[0]["lat"] == pytest.approx(LABELED_LAT)
    assert got[0]["lon"] == pytest.approx(LABELED_LON)


def test_get_document_chunks_missing_id(client: TestClient) -> None:
    """A missing document ID should return the uniform not-found string."""
    _initialize(client)
    text = _call_tool(client, "get_document_chunks", {"doc_id": "missing-doc"})
    assert text == "Document chunks not found."


def test_large_document_chunks_unchanged_and_health_stays_fast(
    rag_root: Path,
    accnt_root: Path,
    rag_storage: RagStorage,
    fake_embed: Callable[[str], list[float]],
    monkeypatch: MonkeyPatch,
) -> None:
    """Large-doc MCP results match the naive scan; ``/health`` stays off-loop."""
    from rag.geo_index import enrich_document_chunks as real_enrich

    _fulltext, chunks = _build_large_document(rag_storage)
    expected = _naive_enrich(rag_storage, DOC_ID, chunks)
    started = Event()

    def _slow(storage: RagStorage, doc_id: str, chunk_list: list[Any]) -> list[Any]:
        """Hold the worker thread after the real enrich so health can race it."""
        result = real_enrich(storage, doc_id, chunk_list)
        started.set()
        time.sleep(0.4)
        return result

    monkeypatch.setattr("rag.mcp_tools.enrich_document_chunks", _slow)

    health_ms: list[float] = []

    with patched_embeddings(fake_embed):
        from rag.app import create_app

        app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
        with TestClient(app, headers=AUTH_HEADERS) as client:

            def _probe() -> None:
                """Hit /health while get_document_chunks is in the worker thread."""
                assert started.wait(timeout=8)
                t0 = time.perf_counter()
                response = client.get("/health")
                health_ms.append((time.perf_counter() - t0) * 1000)
                assert response.status_code == 200

            _initialize(client)
            probe = threading.Thread(target=_probe)
            probe.start()
            text = _call_tool(
                client, "get_document_chunks", {"doc_id": DOC_ID}, call_id=2
            )
            probe.join(timeout=8)
            items = json.loads(text)

    assert health_ms, "health probe did not run"
    assert health_ms[0] < 400
    assert items == expected
    assert len(items) == LARGE_CHUNK_COUNT
    assert items[0]["lat"] == pytest.approx(LABELED_LAT)
    assert items[7]["lat"] == pytest.approx(CHUNK_OWN_LAT)
