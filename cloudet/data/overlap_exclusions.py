"""ICP overlaps left out of the adjustment by a decision (``registration/excluded_edges.json``).

An overlap ICP computed well can still be one the adjustment should not use (no surface in it that fixes the
two scans' relative pose: a cell of flat targets, say). That decision is project data: the pair, why, and the
day it was taken. Adjust, Check (the leave-one-out test) and ``cloudet register`` leave those pairs out; the
edges' cache (``registration/edges/``) is not touched, so the decision outlives computing the ICP again.

A run may also leave pairs out for itself only (``cloudet register --exclude-edge A-B``): those are marked
``temporary`` and are not written here. Either way the pairs an adjustment left out are saved with it
(``transforms.json`` "excluded_edges"), and re-adjustments of the adjustment in use (Check) take them from there.

File::

    {"version": 1,
     "excluded_edges": [{"scans": ["scan_12", "scan_13"], "reason": "…", "date": "2026-11-28"}],
     "removed": [{"scans": […], "reason": "…", "date": "…", "removed": "…"}]}

The two scans are kept sorted: a pair has no direction. A decision taken back (used again) is kept under
"removed" with the day it was taken back. Keys this code does not know (a hand-added note, by whom) are kept as they
are when the file is written again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date as _date
from pathlib import Path

from cloudet.data.registration_files import registration_dir
from cloudet.data.formats import EXCLUSIONS, load_payload, store_payload

__all__ = ["EXCLUSIONS_VERSION", "EdgeExclusion", "add_edge_exclusion", "exclusions_doc", "exclusions_from_doc",
           "exclusions_path", "load_edge_exclusions", "overlap_exclusion", "overlap_pair_label", "parse_pair", "remove_edge_exclusion",
           "save_edge_exclusions", "temporary_exclusions"]

EXCLUSIONS_VERSION = 1
TEMPORARY_REASON = "left out for this run only (--exclude-edge)"
_KEYS = ("scans", "reason", "date", "temporary")


@dataclass(frozen=True)
class EdgeExclusion:
    scans: tuple[str, str]  # sorted
    reason: str
    date: str = ""
    temporary: bool = False
    extra: dict = field(default_factory=dict, compare=False, hash=False)  # keys this code does not know: kept

    @property
    def pair(self) -> frozenset:
        return frozenset(self.scans)

    def why(self) -> str:
        """The note an edge left out by it carries."""
        if self.temporary:
            return f"excluded: {self.reason}"
        return f"excluded{' ' + self.date if self.date else ''}" + (f": {self.reason}" if self.reason else "")

    def exclusion_payload(self) -> dict:
        """Encode the overlap exclusion for storage."""
        return {**self.extra, "scans": list(self.scans), "reason": self.reason, "date": self.date,
                **({"temporary": True} if self.temporary else {})}


def overlap_exclusion(a: str, b: str, reason: str, date: str = "", temporary: bool = False, extra=None, *,
          reason_required: bool = True) -> EdgeExclusion:
    """Validate and build a decision about the use of a scan pair."""
    a, b = str(a).strip(), str(b).strip()
    if not a or not b:
        raise ValueError("an excluded overlap needs two scans")
    if a == b:
        raise ValueError(f"an overlap is between two scans, not {a} with itself")
    reason = str(reason or "").strip()
    if not reason and reason_required:
        raise ValueError(f"say why the overlap {a}–{b} is left out (a reason is required)")
    date = str(date or "")
    if date:
        try:
            _date.fromisoformat(date)
        except ValueError:
            raise ValueError(f"the overlap {a}–{b}: {date!r} is not a date (YYYY-MM-DD)") from None
    return EdgeExclusion(tuple(sorted((a, b))), reason, date, bool(temporary), dict(extra or {}))


def overlap_pair_label(pair) -> str:
    a, b = sorted(pair)
    return f"{a}–{b}"


def exclusions_path(root: str | Path) -> Path:
    return registration_dir(root) / "excluded_edges.json"


def exclusions_from_doc(items) -> list[EdgeExclusion]:
    """The exclusions of a list as written (the file's, or a transforms.json's); one pair twice is refused."""
    out, seen = [], set()
    if not isinstance(items, list):
        raise ValueError("excluded edges: a list is expected")
    for d in items:
        if not isinstance(d, dict) or not isinstance(d.get("scans"), (list, tuple)) or len(d["scans"]) != 2:
            raise ValueError(f"excluded edges: an entry needs its two scans: {d!r}")
        if "reason" not in d:  # Keep an empty reason when the user supplied none.
            raise ValueError(f"excluded edges: an entry needs its reason (may be empty): {d!r}")
        e = overlap_exclusion(*d["scans"], d.get("reason", ""), d.get("date", ""), d.get("temporary", False),
                  {k: v for k, v in d.items() if k not in _KEYS}, reason_required=False)
        if e.pair in seen:
            raise ValueError(f"excluded edges: {overlap_pair_label(e.pair)} is there twice")
        seen.add(e.pair)
        out.append(e)
    return out


def exclusions_doc(exclusions) -> list[dict]:
    return [e.exclusion_payload() for e in exclusions]


def _read_doc(root) -> dict:
    path = exclusions_path(root)
    try:
        doc = load_payload(path, EXCLUSIONS)
    except FileNotFoundError:
        return {}
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: not an excluded-edges file")
    v = doc.get("version", EXCLUSIONS_VERSION)
    if v != EXCLUSIONS_VERSION:
        raise ValueError(f"{path}: version {v} is not known (this cloudet reads {EXCLUSIONS_VERSION})")
    if not isinstance(doc.get("removed", []), list):
        raise ValueError(f"{path}: \"removed\" is not a list")
    return doc


def load_edge_exclusions(root: str | Path) -> list[EdgeExclusion]:
    """The recorded exclusions ([] without the file). A file that cannot be read raises (an adjustment does not
    go on as if there were none)."""
    out = exclusions_from_doc(_read_doc(root).get("excluded_edges") or [])
    if any(e.temporary for e in out):
        raise ValueError(f"{exclusions_path(root)}: a temporary exclusion is not kept in the file")
    return out


def save_edge_exclusions(root: str | Path, exclusions, *, removed=()) -> Path:
    """Write the record: ``exclusions``, and the decisions in ``removed`` added to those taken back. The file's
    other keys are kept."""
    exclusions = [e for e in exclusions]
    if any(e.temporary for e in exclusions):
        raise ValueError("a temporary exclusion is not kept in the file")
    exclusions_from_doc(exclusions_doc(exclusions))  # the same checks as reading it back
    doc = _read_doc(root)
    doc.update({"version": EXCLUSIONS_VERSION, "excluded_edges": exclusions_doc(exclusions)})
    if removed:
        doc["removed"] = [*(doc.get("removed") or []), *removed]
    return store_payload(exclusions_path(root), EXCLUSIONS, doc, root=root)


def add_edge_exclusion(root: str | Path, a: str, b: str, reason: str, *, date: str | None = None,
                       reason_required: bool = True) -> EdgeExclusion:
    """Record the overlap a–b as left out, with why (today's date unless ``date``). A pair already recorded is
    refused (remove it first to change its reason). ``reason_required=False``: the observation's use checkbox,
    where the reason is optional (the date is kept all the same)."""
    e = overlap_exclusion(a, b, reason, date if date is not None else _date.today().isoformat(),
              reason_required=reason_required)
    cur = load_edge_exclusions(root)
    if any(x.pair == e.pair for x in cur):
        raise ValueError(f"the overlap {overlap_pair_label(e.pair)} is already recorded as left out")
    save_edge_exclusions(root, [*cur, e])
    return e


def remove_edge_exclusion(root: str | Path, a: str, b: str) -> EdgeExclusion:
    """Take the overlap a–b out of the record (Adjust uses it again); returns what was removed."""
    pair = frozenset((str(a).strip(), str(b).strip()))
    cur = load_edge_exclusions(root)
    gone = [x for x in cur if x.pair == pair]
    if not gone:
        raise ValueError(f"the overlap {overlap_pair_label(pair)} is not recorded as left out")
    save_edge_exclusions(root, [x for x in cur if x.pair != pair],
                         removed=[{**gone[0].exclusion_payload(), "removed": _date.today().isoformat()}])
    return gone[0]


def parse_pair(text: str, known=None) -> tuple[str, str]:
    """Two scans from ``"scan_13-scan_12"`` (or with "–", "," or ":" between them). With ``known`` (the scan ids)
    a "-" inside a scan id is told from the one between the two; both must be known."""
    text = str(text).strip()
    cuts = [m.start() for m in re.finditer(r"[-–,:]", text)]
    options = [(text[:i].strip(), text[i + 1:].strip()) for i in cuts]
    options = [(a, b) for a, b in options if a and b]
    if known is not None:
        known = set(known)
        options = [(a, b) for a, b in options if a in known and b in known]
    if len(options) != 1:
        what = "two known scans" if known is not None else "two scans"
        raise ValueError(f"{text!r}: give an overlap as {what} joined by '-' (e.g. scan_13-scan_12)")
    a, b = options[0]
    if a == b:
        raise ValueError(f"{text!r}: an overlap is between two scans")
    return a, b


def temporary_exclusions(pairs) -> list[EdgeExclusion]:
    """Exclusions for one run only (not recorded)."""
    out, seen = [], set()
    for a, b in pairs:
        e = overlap_exclusion(a, b, TEMPORARY_REASON, temporary=True)
        if e.pair not in seen:
            seen.add(e.pair)
            out.append(e)
    return out
