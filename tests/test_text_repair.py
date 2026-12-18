"""Synthetic tests for the Mac Roman / Mac Central European text repair."""

from __future__ import annotations

from types import SimpleNamespace

import rag.processing as processing
from rag.pdf_figures import _layout_blocks, _ocr_from_text_layer
from rag.pdf_pages import _search_text_layer_words
from rag.text_repair import (
    garble_czech_mac,
    looks_garbled,
    repair_czech_mac,
    repair_if_garbled,
)

GARBLED = "Vpravdû krásn˘m ‰koln˘ ¤eka a Ïába, Ïivot je krásn˘ v lese. "
FIXED = "Vpravdě krásným školný Řeka a žába, život je krásný v lese. "
GARBLED_LONG = GARBLED * 3


def test_examples_map():
    assert repair_czech_mac("Vpravdû krásn˘m") == "Vpravdě krásným"
    assert repair_czech_mac("¤eka") == "Řeka"
    assert repair_czech_mac("ß ∆ ☃ á") == "ß ∆ ☃ á"  # unencodable / shared stay


def test_garbled_detected_and_repaired():
    assert looks_garbled(GARBLED_LONG)
    assert repair_if_garbled(GARBLED_LONG) == FIXED * 3
    assert repair_if_garbled("Vpravdû krásn˘m") == "Vpravdû krásn˘m"  # too little evidence


def test_clean_text_unchanged():
    clean = [
        "Vpravdě krásným místě žije příliš žlutý kůň, řeka šumí. Ať Čech.",
        "Das schöne Mädchen aß Käse für 5 €. Größe, Fuß, Übung.",
        "Il est sûr qu'en août, à Noël, la ﬁn de l'été est très belle. ÈÀ",
        "The ﬁrst ﬁne ﬁsh ﬂew over 20‰ of the ﬁeld; ﬁnd ﬁx ﬁnal ﬂat. " * 5,
        "Não há ação sem coração, informação é emoção. 12‰ and 5€",
        "plain ascii",
        "",
    ]
    for text in clean:
        assert not looks_garbled(text), text
        assert repair_if_garbled(text) == text


def test_garble_inverse_roundtrip():
    for variant in garble_czech_mac("krásným ěščřžýťďňů Řeka"):
        assert repair_czech_mac(variant) == "krásným ěščřžýťďňů Řeka"
    assert garble_czech_mac("Řeka") == ["€eka", "¤eka"]


def test_extract_pdf_text_repairs_pypdf_output(monkeypatch):
    class Page:
        def __init__(self, text):
            self._t = text

        def extract_text(self):
            return self._t

    class Reader:
        def __init__(self, *_a, **_k):
            self.pages = [Page(GARBLED_LONG), Page("Dalsi stranka"), Page("Krátk˘ ˘")]

    monkeypatch.setattr(processing, "PdfReader", Reader)
    full, pages = processing.extract_pdf_text(b"x")
    assert pages[0]["text"] == FIXED * 3
    assert pages[2]["text"] == "Krátký ý"
    assert "Vpravdě krásným" in full and "û" not in full


def test_extract_pdf_text_clean_untouched(monkeypatch):
    clean = "Il est sûr qu'en août la ﬁn est là. 5 € 20‰"

    class Page:
        def extract_text(self):
            return clean

    class Reader:
        def __init__(self, *_a, **_k):
            self.pages = [Page()]

    monkeypatch.setattr(processing, "PdfReader", Reader)
    full, pages = processing.extract_pdf_text(b"x")
    assert full == clean and pages[0]["text"] == clean


class FakePage:
    def __init__(self, text="", words=()):
        self._text = text
        self._words = list(words)

    def get_text(self, kind="text"):
        if kind == "dict":
            return {
                "blocks": [
                    {
                        "type": 0,
                        "bbox": (0, 0, 1, 1),
                        "lines": [
                            {"bbox": (0, 0, 1, 1), "spans": [{"text": "Obr. 1 Vpravdû"}]}
                        ],
                    }
                ]
            }
        if kind == "words":
            return self._words
        return self._text

    def get_textbox(self, _bbox):
        return "krásn˘m û"


def test_caption_and_textbox_repair():
    assert _layout_blocks(FakePage(), repair=True)[0]["text"] == "Obr. 1 Vpravdě"
    assert _layout_blocks(FakePage())[0]["text"] == "Obr. 1 Vpravdû"
    assert _ocr_from_text_layer(FakePage(), (0, 0, 1, 1), repair=True)[0] == "krásným ě"
    assert _ocr_from_text_layer(FakePage(), (0, 0, 1, 1))[0] == "krásn˘m û"


def test_page_word_matching():
    page = SimpleNamespace(
        get_text=lambda kind="text": [(0, 0, 10, 10, "krásn˘m", 0, 0, 0)]
    )
    kwargs = dict(page_width=100.0, page_height=100.0, max_hits=5)
    assert _search_text_layer_words(page, "krásným", garbled=True, **kwargs)
    assert not _search_text_layer_words(page, "krásným", **kwargs)
