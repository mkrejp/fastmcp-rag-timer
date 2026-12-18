"""Repair Czech text whose Mac Central European bytes were read as Mac Roman.

Some typeset PDFs carry a text layer such as ``Vpravdû krásn˘m`` that should
read ``Vpravdě krásným``. Each non-ASCII character is re-encoded with
``mac_roman`` and decoded with ``mac_latin2``. The repair is never applied
blindly: :func:`looks_garbled` must see clear evidence first.
"""

from __future__ import annotations

import re

# Python's mac_roman has the euro sign at 0xDB; older PDFs show ``¤`` there.
_SPECIAL = {"¤": "Ř"}

# Czech-specific letters; a garbled text gains many of them when repaired.
_CZECH_LETTERS = frozenset("ěščřžýťďňůĚŠČŘŽŤĎŇŮ")

# Marks that essentially never occur in clean text of the languages we ingest.
_STRONG_MARKERS = frozenset("˘Ï¤")

_INWORD_PERMILLE = re.compile(r"[^\W\d_]‰[^\W\d_]")

_MIN_STRONG = 2
_MIN_GAIN = 5
_MIN_GAIN_RATIO = 0.01  # repaired Czech letters per alphabetic character


def repair_char(c: str) -> str:
    if c.isascii():
        return c
    if c in _SPECIAL:
        return _SPECIAL[c]
    try:
        return c.encode("mac_roman").decode("mac_latin2")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return c


def repair_czech_mac(text: str) -> str:
    """Unconditionally apply the character mapping."""
    return "".join(repair_char(c) for c in text)


def _strong_count(text: str) -> int:
    n = sum(1 for c in text if c in _STRONG_MARKERS)
    return n + len(_INWORD_PERMILLE.findall(text))


def looks_garbled(text: str) -> bool:
    """True only when ``text`` clearly shows the Mac Roman/Latin2 mix-up."""
    if not text or text.isascii():
        return False
    if _strong_count(text) < _MIN_STRONG:
        return False
    repaired = repair_czech_mac(text)
    gain = sum(1 for c in repaired if c in _CZECH_LETTERS) - sum(
        1 for c in text if c in _CZECH_LETTERS
    )
    letters = sum(1 for c in text if c.isalpha()) or 1
    return gain >= _MIN_GAIN and gain / letters >= _MIN_GAIN_RATIO


def repair_if_garbled(text: str) -> str:
    """Repair ``text`` only if :func:`looks_garbled` says so."""
    return repair_czech_mac(text) if looks_garbled(text) else text


def garble_czech_mac(text: str) -> list[str]:
    """Inverse mapping (for searching a garbled text layer); variants for Ř."""

    def one(c: str, euro: bool) -> str:
        if c.isascii():
            return c
        if c == "Ř":
            return "€" if euro else "¤"
        try:
            return c.encode("mac_latin2").decode("mac_roman")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return c

    variants = ["".join(one(c, True) for c in text)]
    if "Ř" in text:
        variants.append("".join(one(c, False) for c in text))
    return variants
