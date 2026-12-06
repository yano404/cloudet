"""The photogrammetry's point names: Z + symbol + face direction + face number + marker number
(photogrammetry/upstream_marker_name.pdf, page 2). ZTXU11: Rail (TX), upstream face (U), face 1, marker 1.

The face number is not trusted to tell faces apart: in the survey survey it sometimes counts markers on one
plane (ZPN1U11…ZPN1U21) and does not follow the two levels of Panel One's left plate; the levels are found from the
points (:func:`cloudet.objects.photo.step_proposals`) and a person confirms them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["ALIAS_DETECTORS", "DIRECTIONS", "SYMBOLS", "SYMBOL_ALIASES", "PhotoName", "parse_photo_name"]

# the PDF's table (page 2) as it is: symbol -> detector
SYMBOLS = {
    "COVER": "COVER",
    "BASE": "BASE",
    "B1": "Block One",
    "BD": "Duct between blocks",
    "B2": "Block Two",
    "TX": "Rail",
    "BOX": "BOX",
    "F1": "Panel One",
    "F2": "Panel Two",
    "HP": "Rear Bracket",
    "HF": "Front Bracket",
    "MG": "survey",
    "POST": "POST",
    "HME": "Inner Stand",
    "HMP": "Outer Stand",
    "NBP": "Outer Frame",
    "NBL": "Inner Frame",
}
# symbols used in the names but not in the table, read as an object of their own name (the PDF's misprint; the
# user's decision 2026-12-01: SQ is the FRAME, whose page names its markers ZFRD…; DB is the table's BD, the beam
# duct between Block One and Block Two). Whether the table's COVER row is the FRAME too is not decided. Other symbols not in the
# table are kept as written and said (report.md, open points).
SYMBOL_ALIASES = {"SQ": "FRAME", "DB": "BD"}
ALIAS_DETECTORS = {"FRAME": "FRAME"}
DIRECTIONS = {"L": "left", "R": "right", "T": "top", "U": "upstream", "D": "downstream", "B": "bottom"}

_NAME = re.compile(r"^Z(?P<sym>[A-Z][A-Z0-9]*?)(?P<dir>[LRTUDB])(?P<num>\d{2,})$")


@dataclass(frozen=True)
class PhotoName:
    name: str
    symbol: str  # as in the table (an alias read as its symbol)
    written: str  # the symbol as written in the name
    direction: str  # L R T U D B
    face_number: int  # the first digit (not trusted to tell faces apart, see the module docstring)
    marker_number: int
    known: bool  # the symbol is in the table (directly or through an alias)

    @property
    def detector(self) -> str:
        return SYMBOLS.get(self.symbol) or ALIAS_DETECTORS.get(self.symbol, self.symbol)


def parse_photo_name(name: str) -> PhotoName | None:
    """``name`` read by the naming rule, or None when it does not follow it. The symbol is the longest one of
    the table (or an alias) that leaves a direction letter and two or more digits; a symbol not in the table is
    kept as written (``known`` False)."""
    s = str(name).strip()
    if not s.startswith("Z"):
        return None
    table = sorted({*SYMBOLS, *SYMBOL_ALIASES}, key=len, reverse=True)
    for sym in table:
        rest = s[1 + len(sym):]
        if s[1:].startswith(sym) and re.fullmatch(r"[LRTUDB]\d{2,}", rest):
            return PhotoName(s, SYMBOL_ALIASES.get(sym, sym), sym, rest[0], int(rest[1]), int(rest[2:]), True)
    m = _NAME.match(s)
    if not m:
        return None
    num = m.group("num")
    return PhotoName(s, m.group("sym"), m.group("sym"), m.group("dir"), int(num[0]), int(num[1:]), False)


def example_name_rules():
    """Offer the layout design's explicit number sets alongside the survey's symbols."""
    from dataclasses import replace

    from cloudet.project.name_rules import FaceRule, NameRules, ObjectRule, PATTERN

    symbols = {symbol: name for symbol, name in SYMBOLS.items() if symbol != "MG"}
    symbols.update({"SQ": "FRAME", "DB": SYMBOLS["BD"]})
    grouped = {}
    for symbol, name in symbols.items():
        grouped.setdefault(name, []).append(symbol)
    faces = tuple(FaceRule(name, letter) for letter, name in DIRECTIONS.items())
    objects = []
    for name, codes in grouped.items():
        obj = ObjectRule(name, tuple(codes), faces)
        if name == "Block One":
            obj = replace(obj, faces=(*faces, FaceRule("downstream flange", "D", "21, 22, 24")))
        if name == "Panel One":
            obj = replace(obj, faces=(*faces, FaceRule("left plate", "L", "12, 13, 17, 18")))
        objects.append(obj)
    return NameRules(tuple(objects), PATTERN)
