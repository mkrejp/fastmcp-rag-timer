"""Synthetic filesystem confinement checks, runnable with stdlib unittest."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

from rag.storage import CatalogDocumentUnavailable, RagStorage

DOC = "12345678-1234-4234-8234-123456789abc"
OTHER = "22345678-1234-4234-8234-123456789abc"
UNKNOWN = "32345678-1234-4234-8234-123456789abc"
TEXT = "synthetic catalog text"
DIGEST = hashlib.sha256(TEXT.encode()).hexdigest()


def write_fixture(root: Path, doc_id: str = DOC, *, catalog: bool = True) -> Path:
    """Write fake artifacts under an isolated temporary reader root only."""
    directory = root / "processed" / doc_id
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        "doc_id": doc_id,
        "filename": "fixture.txt",
        "mime": "text/plain",
        "sha256": DIGEST,
        "uploaded_at": "2026-01-01T00:00:00Z",
        "chunk_count": 1,
        "status": "ready",
        "original_path": f"originals/{doc_id}/fixture.txt",
        "fulltext_path": f"processed/{doc_id}/fulltext.txt",
        "chunks_path": f"processed/{doc_id}/chunks.json",
    }
    (directory / "meta.json").write_text(json.dumps(metadata), encoding="utf-8")
    (directory / "fulltext.txt").write_text(TEXT, encoding="utf-8")
    (directory / "chunks.json").write_text(
        json.dumps([{"text": TEXT, "page": 0}]), encoding="utf-8"
    )
    if catalog:
        (root / "index.json").write_text(
            json.dumps([{"doc_id": doc_id, "sha256": DIGEST}]), encoding="utf-8"
        )
    return directory


@unittest.skipUnless(
    hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd,
    "requires Linux-style no-follow directory-relative opens",
)
class CatalogDocumentConfinementTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "reader"
        self.root.mkdir()
        self.storage = RagStorage(self.root)
        self.doc = write_fixture(self.root)
        self.outside = Path(temp.name) / "outside"
        self.outside.mkdir()
        (self.outside / "fulltext.txt").write_text("outside fixture", encoding="utf-8")
        (self.outside / "chunks.json").write_text("[]", encoding="utf-8")

    def denied(self, doc_id: str, *, chunks: bool = False) -> None:
        with self.assertRaisesRegex(CatalogDocumentUnavailable, "^Document not found$"):
            with self.storage.catalog_document(doc_id) as view:
                if chunks:
                    view.read_chunks(doc_id)
                else:
                    view.read_fulltext(doc_id)

    def test_exact_catalog_record_and_legacy_artifact_values(self) -> None:
        with self.storage.catalog_document(DOC) as view:
            self.assertEqual(view.read_fulltext(DOC), TEXT)
            self.assertEqual(view.read_chunks(DOC), [{"text": TEXT, "page": 0}])
            self.assertEqual(view.read_meta(DOC).filename, "fixture.txt")
            with self.assertRaises(CatalogDocumentUnavailable):
                view.read_fulltext(OTHER)
        with self.assertRaises(CatalogDocumentUnavailable):
            view.read_fulltext(DOC)

    def test_invalid_unknown_and_uncatalogued_ids_deny(self) -> None:
        write_fixture(self.root, OTHER, catalog=False)
        for doc_id in (
            UNKNOWN,
            OTHER,
            DOC.upper(),
            f" {DOC}",
            f"{DOC}\n",
            "../../outside",
            str(self.outside),
            "a/../" + DOC,
            f"{DOC}/../../outside",
            "%2e%2e%2foutside",
        ):
            self.denied(doc_id)
            self.denied(doc_id, chunks=True)

    def test_duplicate_and_malformed_catalog_and_metadata_deny(self) -> None:
        index = self.root / "index.json"
        row = {"doc_id": DOC, "sha256": DIGEST}
        for data in ([row, row], {"documents": [row]}, [{"doc_id": DOC}], []):
            index.write_text(json.dumps(data), encoding="utf-8")
            self.denied(DOC)
        index.write_text("invalid json", encoding="utf-8")
        self.denied(DOC)
        index.write_text(json.dumps([row]), encoding="utf-8")
        meta = self.doc / "meta.json"
        original = json.loads(meta.read_text(encoding="utf-8"))
        for changes in ({"doc_id": OTHER}, {"sha256": "0" * 64}):
            meta.write_text(json.dumps({**original, **changes}), encoding="utf-8")
            self.denied(DOC)
        meta.unlink()
        self.denied(DOC)

    def test_symlink_artifacts_directory_and_index_deny(self) -> None:
        for name in ("fulltext.txt", "chunks.json", "meta.json"):
            file = self.doc / name
            temp = file.with_suffix(".original")
            file.rename(temp)
            file.symlink_to(temp)  # even a link within root is refused
            self.denied(DOC, chunks=name == "chunks.json")
            file.unlink()
            temp.rename(file)
        actual = self.doc.with_name(OTHER)
        self.doc.rename(actual)
        self.doc.symlink_to(actual, target_is_directory=True)
        self.denied(DOC)
        self.doc.unlink()
        actual.rename(self.doc)
        index = self.root / "index.json"
        saved = self.root / "index-original.json"
        index.rename(saved)
        index.symlink_to(saved)
        self.denied(DOC)
        index.unlink()
        saved.rename(index)
        processed = self.root / "processed"
        moved = self.root / "moved"
        processed.rename(moved)
        processed.symlink_to(moved, target_is_directory=True)
        self.denied(DOC)

    def test_symlink_root_refused(self) -> None:
        alias = self.root.with_name("reader-alias")
        alias.symlink_to(self.root, target_is_directory=True)
        self.storage = RagStorage(alias)
        self.denied(DOC)

    def test_hardlinked_index_metadata_and_artifacts_deny(self) -> None:
        for path in (
            self.root / "index.json",
            self.doc / "meta.json",
            self.doc / "fulltext.txt",
            self.doc / "chunks.json",
        ):
            link = self.outside / (path.name + ".link")
            os.link(path, link)
            try:
                self.denied(DOC, chunks=path.name == "chunks.json")
            finally:
                link.unlink()

    def test_strict_json_rejects_duplicate_and_nonfinite_records(self) -> None:
        index = self.root / "index.json"
        meta = self.doc / "meta.json"
        chunks = self.doc / "chunks.json"
        originals = {p: p.read_text(encoding="utf-8") for p in (index, meta, chunks)}
        for path, invalid in (
            (index, f'[{{"doc_id":"{OTHER}","doc_id":"{DOC}","sha256":"{DIGEST}"}}]'),
            (
                meta,
                originals[meta].replace(
                    f'"doc_id": "{DOC}"', f'"doc_id": "{OTHER}", "doc_id": "{DOC}"'
                ),
            ),
            (chunks, '[{"page":1,"page":0}]'),
            (index, f'[{{"doc_id":"{DOC}","sha256":"{DIGEST}","bad":NaN}}]'),
            (
                meta,
                originals[meta].replace('"chunk_count": 1', '"chunk_count": Infinity'),
            ),
            (chunks, '[{"lat":-Infinity}]'),
            (chunks, '[{"lat":1e999}]'),
        ):
            with self.subTest(path=path.name, data=invalid):
                self.assertNotEqual(invalid, originals[path])
                try:
                    path.write_text(invalid, encoding="utf-8")
                    self.denied(DOC, chunks=path == chunks)
                finally:
                    path.write_text(originals[path], encoding="utf-8")

    def test_root_ancestor_link_refused_and_normal_relative_root_works(self) -> None:
        parent = self.root.parent
        alias = parent / "alias"
        alias.symlink_to(parent, target_is_directory=True)
        self.storage = RagStorage(alias / "reader")
        self.denied(DOC)
        with chdir(parent):
            self.storage = RagStorage(Path("reader"))
            with self.storage.catalog_document(DOC) as view:
                self.assertEqual(view.read_fulltext(DOC), TEXT)
            self.storage = RagStorage(Path("alias") / "reader")
            self.denied(DOC)
            self.storage = RagStorage(Path("reader") / ".." / "reader")
            self.denied(DOC)
        self.storage = RagStorage(self.root.absolute())
        with self.storage.catalog_document(DOC) as view:
            self.assertEqual(view.read_fulltext(DOC), TEXT)

    def test_nonregular_artifact_does_not_block_or_read(self) -> None:
        p = self.doc / "fulltext.txt"
        p.unlink()
        os.mkfifo(p)
        self.denied(DOC)

    def test_open_document_anchor_does_not_follow_replaced_path(self) -> None:
        with self.storage.catalog_document(DOC) as view:
            move = self.doc.with_name(OTHER)
            self.doc.rename(move)
            self.doc.symlink_to(self.outside, target_is_directory=True)
            self.assertEqual(view.read_fulltext(DOC), TEXT)
        self.denied(DOC)


if __name__ == "__main__":
    unittest.main()
