"""Unit tests for catalog paging and simple filename/mime/status filters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from rag.catalog_page import filter_catalog_entries, page_sequence, page_text

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch  # noqa: F401


def test_filter_catalog_entries_filename_substring() -> None:
    """Filename filter is a case-insensitive substring of catalog names."""
    rows: list[dict[str, Any]] = [
        {"filename": "fakt_kupka.md", "mime": "text/markdown", "status": "ready"},
        {"filename": "scan.pdf", "mime": "application/pdf", "status": "ready"},
    ]
    matched = filter_catalog_entries(rows, filename="KUPKA")
    assert [row["filename"] for row in matched] == ["fakt_kupka.md"]


def test_filter_catalog_entries_mime_and_status_exact() -> None:
    """Mime and status filters match case-insensitively and exactly."""
    rows: list[dict[str, Any]] = [
        {"filename": "a.md", "mime": "text/markdown", "status": "ready"},
        {"filename": "b.md", "mime": "text/markdown", "status": "error"},
        {"filename": "c.pdf", "mime": "application/pdf", "status": "ready"},
    ]
    matched = filter_catalog_entries(rows, mime="TEXT/MARKDOWN", status="ready")
    assert [row["filename"] for row in matched] == ["a.md"]


def test_page_sequence_default_is_full_list() -> None:
    """limit=0 and offset=0 keep the whole sequence (compatible default)."""
    items = ["a", "b", "c"]
    page, total = page_sequence(items)
    assert page == items
    assert total == 3


def test_page_sequence_slices_and_reports_total() -> None:
    """limit/offset page without dropping the unpaged total."""
    page, total = page_sequence(["a", "b", "c", "d"], offset=1, limit=2)
    assert page == ["b", "c"]
    assert total == 4
    rest, rest_total = page_sequence(["a", "b", "c"], offset=1, limit=0)
    assert rest == ["b", "c"]
    assert rest_total == 3


def test_page_sequence_rejects_negatives() -> None:
    """Negative offset or limit is an error, not a Python slice surprise."""
    with pytest.raises(ValueError, match="offset"):
        page_sequence(["a"], offset=-1)
    with pytest.raises(ValueError, match="limit"):
        page_sequence(["a"], limit=-1)


def test_page_text_slices_characters() -> None:
    """Text paging is by character so large fulltext can be fetched in windows."""
    sliced, total = page_text("abcdefghij", offset=2, limit=3)
    assert sliced == "cde"
    assert total == 10
    rest, rest_total = page_text("abcd", offset=2, limit=0)
    assert rest == "cd"
    assert rest_total == 4
