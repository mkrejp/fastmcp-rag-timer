"""Tests for pdf_figure detection, summary, and ingest integration."""

from __future__ import annotations

import hashlib
import os
from typing import TYPE_CHECKING

import pymupdf as fitz
import pytest

from rag.config import (
    resolve_figure_image_format,
    resolve_figure_jpeg_quality,
    resolve_figure_min_area_ratio,
)
from rag.payloads import build_figure_content_summary
from rag.pdf_figures import (
    collect_raw_placements,
    compute_verification,
    encode_figure,
    iterate_figure_records,
    merge_placements,
)
from rag.processing import process_document
from tests.fixtures.pdf_figure_factory import (
    build_duplicate_placement_pdf,
    build_figure_caption_pdf,
    build_ocr_label_pdf,
    build_small_icon_pdf,
    build_tiled_figure_pdf,
)

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch


def test_figure_content_summary_fallback_when_empty() -> None:
    """Caption-less figures still get a non-empty page-label text body."""
    text = build_figure_content_summary(
        page_number=2,
        caption=None,
        summary="",
        ocr_text=None,
    )
    assert text
    assert "3" in text


def test_small_icon_yields_no_raw_placements() -> None:
    """Icons below the area threshold must not become figure candidates."""
    pdf = build_small_icon_pdf()
    raw = collect_raw_placements(pdf, min_area_ratio=resolve_figure_min_area_ratio())
    assert raw == []


def test_large_figure_with_caption_and_refs() -> None:
    """50% figure gets caption-related refs and can reach auto_checked."""
    pdf = build_figure_caption_pdf()
    _full, chunks = process_document("book.pdf", pdf)
    figures = list(
        iterate_figure_records(
            pdf,
            doc_id="doc-1",
            parent_document="book.pdf",
            doc_sha256="abc" * 21,
            chunks=chunks,
        )
    )
    assert len(figures) == 1
    payload = figures[0].payload
    assert payload["source_type"] == "pdf_figure"
    assert payload.get("caption")
    assert "Kostel" in (payload.get("caption") or "")
    refs = payload.get("related_text_refs") or []
    kinds = {r.get("kind") for r in refs}
    assert "caption" in kinds
    assert payload["verification_status"] in ("auto_checked", "unverified")
    assert payload["area_ratio"] >= resolve_figure_min_area_ratio()


def test_duplicate_placements_two_records() -> None:
    """Same image on two pages produces two figure records."""
    pdf = build_duplicate_placement_pdf()
    _full, chunks = process_document("dup.pdf", pdf)
    figures = list(
        iterate_figure_records(
            pdf,
            doc_id="doc-dup",
            parent_document="dup.pdf",
            doc_sha256="def" * 21,
            chunks=chunks,
        )
    )
    assert len(figures) == 2
    assert figures[0].payload["image_id"] == figures[1].payload["image_id"]


def test_tiled_merge_single_figure() -> None:
    """Four tiles merge into one figure with tiled=true."""
    pdf = build_tiled_figure_pdf()
    raw = collect_raw_placements(pdf, min_area_ratio=None)
    merged = merge_placements(raw, page_count=1)
    assert len(merged) == 1
    assert merged[0].tiled is True
    _full, chunks = process_document("tile.pdf", pdf)
    figures = list(
        iterate_figure_records(
            pdf,
            doc_id="doc-tile",
            parent_document="tile.pdf",
            doc_sha256="fed" * 21,
            chunks=chunks,
        )
    )
    assert len(figures) == 1
    assert figures[0].payload.get("tiled") is True
    assert figures[0].payload["area_ratio"] >= resolve_figure_min_area_ratio()


def test_summary_sentences_grounded() -> None:
    """Extractive summary sentences must reference valid related_text_refs."""
    refs = [
        {"page": 0, "chunk_index": 0, "kind": "caption", "score": 0.9},
        {"page": 1, "chunk_index": 1, "kind": "explicit_ref", "score": 0.85},
    ]
    sentences = [
        {"text": "Obr. 3 Kostel", "ref": 0},
        {"text": "jak ukazuje obr. 3", "ref": 1},
    ]
    spans = ["Obr. 3 Kostel sv. Jakuba", "jak ukazuje obr. 3, byl kostel"]
    checks, conf, status, _verified = compute_verification(
        area_ratio=0.5,
        caption="Obr. 3 Kostel sv. Jakuba",
        explicit_ref_count=1,
        ocr_text="",
        ocr_confidence=None,
        ocr_source="none",
        summary_sentences=sentences,
        related_text_refs=refs,
        span_texts=spans,
        decorative=False,
        min_ratio=resolve_figure_min_area_ratio(),
    )
    assert checks["summary_grounded"] is True
    assert status in ("auto_checked", "unverified")
    assert conf > 0.5


@pytest.mark.integration
def test_ocr_on_rendered_figure(monkeypatch: MonkeyPatch) -> None:
    """Tesseract OCR on a rendered figure clip (skipped when unavailable)."""
    from rag.ocr import tesseract_is_available

    if not tesseract_is_available():
        pytest.skip("Tesseract not installed")
    pdf = build_ocr_label_pdf()
    _full, chunks = process_document("ocr.pdf", pdf)
    figures = list(
        iterate_figure_records(
            pdf,
            doc_id="doc-ocr",
            parent_document="ocr.pdf",
            doc_sha256="aaa" * 21,
            chunks=chunks,
        )
    )
    assert len(figures) == 1
    payload = figures[0].payload
    raw = (payload.get("ocr_text_raw") or "").upper()
    assert "HOSTINEC" in raw or "LIPY" in raw


def _noisy_pix() -> fitz.Pixmap:
    """A photo-like clip: PNG cannot compress noise, JPEG can."""
    return fitz.Pixmap(fitz.csRGB, 200, 200, os.urandom(200 * 200 * 3), False)


def test_figure_clips_stay_png_by_default(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.delenv("FIGURE_IMAGE_FORMAT", raising=False)
    assert resolve_figure_image_format() == "png"
    data, extension = encode_figure(_noisy_pix(), "png", 80)
    assert extension == ".png" and data.startswith(b"\x89PNG")


def test_jpeg_is_used_only_when_it_is_smaller() -> None:
    noisy = _noisy_pix()
    data, extension = encode_figure(noisy, "jpeg", 80)
    assert extension == ".jpg" and data.startswith(b"\xff\xd8")
    assert len(data) < len(noisy.tobytes("png"))
    blank = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 200), False)
    blank.clear_with(255)
    assert encode_figure(blank, "jpeg", 80)[1] == ".png"


def test_figure_format_settings(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("FIGURE_IMAGE_FORMAT", " JPEG ")
    assert resolve_figure_image_format() == "jpeg"
    monkeypatch.setenv("FIGURE_IMAGE_FORMAT", "webp")
    with pytest.raises(ValueError, match="png or jpeg"):
        resolve_figure_image_format()
    for raw, quality in (("", 80), ("10", 40), ("100", 95), ("70", 70)):
        monkeypatch.setenv("FIGURE_JPEG_QUALITY", raw)
        assert resolve_figure_jpeg_quality() == quality


@pytest.mark.parametrize("image_format", ["png", "jpeg"])
def test_figure_record_names_the_file_it_holds(
    monkeypatch: MonkeyPatch, image_format: str
) -> None:
    monkeypatch.setenv("FIGURE_IMAGE_FORMAT", image_format)
    pdf = build_figure_caption_pdf()
    _full, chunks = process_document("book.pdf", pdf)
    [figure] = list(
        iterate_figure_records(
            pdf,
            doc_id="doc-1",
            parent_document="book.pdf",
            doc_sha256="abc" * 21,
            chunks=chunks,
        )
    )
    image_id = figure.payload["image_id"]
    assert figure.payload["file_path"].endswith(f"{image_id}{figure.extension}")
    assert hashlib.sha256(figure.image_bytes).hexdigest().startswith(image_id)
    magic = {".png": b"\x89PNG", ".jpg": b"\xff\xd8"}[figure.extension]
    assert figure.image_bytes.startswith(magic)
    if image_format == "png":
        assert figure.extension == ".png"
