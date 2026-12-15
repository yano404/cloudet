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
        """Identify the overlap independently of scan order."""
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
    """Show the scan names in their stable record order."""
    first_scan, second_scan = sorted(pair)
    return f"{first_scan}–{second_scan}"


def exclusions_path(root: str | Path) -> Path:
    """Locate the persistent decisions about which overlaps to leave out."""
    return registration_dir(root) / "excluded_edges.json"


def exclusions_from_doc(items) -> list[EdgeExclusion]:
    """Decode exclusions from project or solution records, rejecting repeated pairs."""
    exclusions, seen_pairs = [], set()
    if not isinstance(items, list):
        raise ValueError("excluded edges: a list is expected")
    for entry in items:
        if not isinstance(entry, dict) or not isinstance(entry.get("scans"), (list, tuple)) or len(entry["scans"]) != 2:
            raise ValueError(f"excluded edges: an entry needs its two scans: {entry!r}")
        if "reason" not in entry:  # Keep an empty reason when the user supplied none.
            raise ValueError(f"excluded edges: an entry needs its reason (may be empty): {entry!r}")
        exclusion = overlap_exclusion(
            *entry["scans"], entry.get("reason", ""), entry.get("date", ""), entry.get("temporary", False),
            {key: value for key, value in entry.items() if key not in _KEYS}, reason_required=False,
        )
        if exclusion.pair in seen_pairs:
            raise ValueError(f"excluded edges: {overlap_pair_label(exclusion.pair)} is there twice")
        seen_pairs.add(exclusion.pair)
        exclusions.append(exclusion)
    return exclusions


def exclusions_doc(exclusions) -> list[dict]:
    """Encode overlap exclusions in the supplied order."""
    return [exclusion.exclusion_payload() for exclusion in exclusions]


def _read_doc(root) -> dict:
    path = exclusions_path(root)
    try:
        doc = load_payload(path, EXCLUSIONS)
    except FileNotFoundError:
        return {}
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: not an excluded-edges file")
    version = doc.get("version", EXCLUSIONS_VERSION)
    if version != EXCLUSIONS_VERSION:
        raise ValueError(f"{path}: version {version} is not known (this cloudet reads {EXCLUSIONS_VERSION})")
    if not isinstance(doc.get("removed", []), list):
        raise ValueError(f"{path}: \"removed\" is not a list")
    return doc


def load_edge_exclusions(root: str | Path) -> list[EdgeExclusion]:
    """The recorded exclusions ([] without the file). A file that cannot be read raises (an adjustment does not
    go on as if there were none)."""
    exclusions = exclusions_from_doc(_read_doc(root).get("excluded_edges") or [])
    if any(exclusion.temporary for exclusion in exclusions):
        raise ValueError(f"{exclusions_path(root)}: a temporary exclusion is not kept in the file")
    return exclusions


def save_edge_exclusions(root: str | Path, exclusions, *, removed=()) -> Path:
    """Write the record: ``exclusions``, and the decisions in ``removed`` added to those taken back. The file's
    other keys are kept."""
    exclusions = list(exclusions)
    if any(exclusion.temporary for exclusion in exclusions):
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
    exclusion = overlap_exclusion(a, b, reason, date if date is not None else _date.today().isoformat(),
                                  reason_required=reason_required)
    current = load_edge_exclusions(root)
    if any(entry.pair == exclusion.pair for entry in current):
        raise ValueError(f"the overlap {overlap_pair_label(exclusion.pair)} is already recorded as left out")
    save_edge_exclusions(root, [*current, exclusion])
    return exclusion


def remove_edge_exclusion(root: str | Path, a: str, b: str) -> EdgeExclusion:
    """Take the overlap a–b out of the record (Adjust uses it again); returns what was removed."""
    pair = frozenset((str(a).strip(), str(b).strip()))
    current = load_edge_exclusions(root)
    removed = [entry for entry in current if entry.pair == pair]
    if not removed:
        raise ValueError(f"the overlap {overlap_pair_label(pair)} is not recorded as left out")
    save_edge_exclusions(root, [entry for entry in current if entry.pair != pair],
                         removed=[{**removed[0].exclusion_payload(), "removed": _date.today().isoformat()}])
    return removed[0]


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
    """Build exclusions for one adjustment without changing project decisions."""
    exclusions, seen_pairs = [], set()
    for first_scan, second_scan in pairs:
        exclusion = overlap_exclusion(first_scan, second_scan, TEMPORARY_REASON, temporary=True)
        if exclusion.pair not in seen_pairs:
            seen_pairs.add(exclusion.pair)
            exclusions.append(exclusion)
    return exclusions
