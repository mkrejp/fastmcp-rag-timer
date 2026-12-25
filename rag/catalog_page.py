"""Paging and simple filters for MCP catalog and document reads."""

from __future__ import annotations

from typing import Any, Mapping, Sequence, TypeVar

T = TypeVar("T")


def filter_catalog_entries(
    entries: Sequence[Mapping[str, Any]],
    *,
    filename: str = "",
    mime: str = "",
    status: str = "",
) -> list[dict[str, Any]]:
    """Return catalog rows matching optional filename/mime/status filters.

    ``filename`` is a case-insensitive substring of the catalog ``filename``.
    ``mime`` and ``status`` are case-insensitive exact matches. Empty filters
    are ignored so existing unfiltered callers keep the full list.
    """
    filename_q = filename.strip().lower()
    mime_q = mime.strip().lower()
    status_q = status.strip().lower()
    matched: list[dict[str, Any]] = []
    for entry in entries:
        if filename_q and filename_q not in str(entry.get("filename") or "").lower():
            continue
        if mime_q and str(entry.get("mime") or "").lower() != mime_q:
            continue
        if status_q and str(entry.get("status") or "").lower() != status_q:
            continue
        matched.append(dict(entry))
    return matched


def page_sequence(
    items: Sequence[T],
    *,
    offset: int = 0,
    limit: int = 0,
) -> tuple[list[T], int]:
    """Return ``(page, total)`` for a sequence.

    ``limit=0`` means the remainder after ``offset`` (full list when both are
    0). Negative values raise ``ValueError``.
    """
    if offset < 0:
        raise ValueError("offset must be >= 0")
    if limit < 0:
        raise ValueError("limit must be >= 0")
    total = len(items)
    if limit == 0:
        return list(items[offset:]), total
    return list(items[offset : offset + limit]), total


def page_text(text: str, *, offset: int = 0, limit: int = 0) -> tuple[str, int]:
    """Return ``(slice, total_chars)`` for processed document text.

    ``limit=0`` means the remainder after ``offset``. Negative values raise
    ``ValueError``.
    """
    if offset < 0:
        raise ValueError("offset must be >= 0")
    if limit < 0:
        raise ValueError("limit must be >= 0")
    total = len(text)
    if limit == 0:
        return text[offset:], total
    return text[offset : offset + limit], total
