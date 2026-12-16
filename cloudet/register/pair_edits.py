"""Apply a manual choice to the correspondence between photos and stickers."""

from dataclasses import dataclass, replace
from datetime import date

from cloudet.data.operations.photo_commands import MATCH_EDIT_NAMES
from cloudet.data.photo_matches import MatchPair, MatchResult
from cloudet.data.records import edit_timestamp


@dataclass(frozen=True)
class MatchEditTime:
    """Use the same time and local date when applying an edit again."""

    at: str
    day: str

    @classmethod
    def now(cls):
        """Capture the times used by the receipt and the pair's note."""
        return cls(edit_timestamp(), date.today().isoformat())


def _note(op: str, reason: str, required: bool, day: str) -> str:
    reason = str(reason or "").strip()
    if not reason and required:
        raise ValueError("say why (a reason is required for a change made by hand)")
    return f"{day} {op}" + (f": {reason}" if reason else "")


def change_match(res: MatchResult, op: str, photo: str, *, reason: str, marker: str | None = None,
                 photo_xyz=None, distance_mm: float | None = None, reason_required: bool = True,
                 time: MatchEditTime | None = None) -> MatchResult:
    """``res`` with one hand change (nothing else changed); refused (ValueError) when it would break one point —
    one sticker or has nothing to act on."""
    if op not in MATCH_EDIT_NAMES:
        raise ValueError(f"unknown change {op!r}")
    time = MatchEditTime.now() if time is None else time
    note = _note(op, reason, reason_required, time.day)
    pairs = list(res.pairs)
    mine = [p for p in pairs if p.photo == photo and (op == "link" or marker is None or p.marker == marker)]
    entry = {"at": time.at, "op": op, "photo": photo, "marker": marker if op == "link" else
             (mine[0].marker if mine else None), "reason": str(reason).strip()}
    res = _recorded(res, entry, mine)
    if op == "link":
        if not marker:
            raise ValueError("link: give the sticker")
        held = [p for p in pairs if p.marker == marker and p.photo != photo and p.excluded]
        if held:
            raise ValueError(f"sticker {marker} is in the excluded pair {held[0].photo}–{marker}; use that pair "
                             "again and unlink it first")
        dropped = [p for p in pairs if p.photo == photo or (p.marker == marker and not p.excluded)]
        pairs = [p for p in pairs if p not in dropped]
        pairs.append(MatchPair(photo, marker, None if photo_xyz is None else tuple(map(float, photo_xyz)),
                               None if distance_mm is None else round(float(distance_mm), 6), fixed=True, note=note))
        freed_m = {p.marker for p in dropped if p.marker != marker}
        freed_p = {p.photo for p in dropped if p.photo != photo}
        um_p = sorted((set(res.unmatched_photo) - {photo}) | freed_p)
        um_m = sorted((set(res.unmatched_markers) - {marker}) | freed_m)
        return replace(res, pairs=pairs, unmatched_photo=um_p, unmatched_markers=um_m)
    if not mine:
        raise ValueError(f"{photo} has no pair to {op}")
    p = mine[0]
    if op == "exclude":
        if p.excluded:
            raise ValueError(f"{photo}–{p.marker} is excluded already")
        new = replace(p, excluded=True, note=note)
    elif op == "include":
        if not p.excluded:
            raise ValueError(f"{photo}–{p.marker} is not excluded")
        taken = [q for q in pairs if q.marker == p.marker and q.photo != photo and not q.excluded]
        if taken:
            raise ValueError(f"sticker {p.marker} is paired with {taken[0].photo} now")
        new = replace(p, excluded=False, note=note)
    else:  # unlink
        if not p.fixed:
            raise ValueError(f"{photo}–{p.marker} was found by the matching, not linked by hand: the next matching "
                             "would find it again; exclude it instead")
        if p.excluded:
            raise ValueError(f"{photo}–{p.marker} is excluded; use it again first")
        pairs.remove(p)
        return replace(res, pairs=pairs, unmatched_photo=sorted({*res.unmatched_photo, photo}),
                       unmatched_markers=sorted({*res.unmatched_markers, p.marker}))
    pairs[pairs.index(p)] = new
    return replace(res, pairs=pairs)


def _recorded(result, entry, pairs_for_point):
    before = None
    if pairs_for_point:
        pair = pairs_for_point[0]
        before = {"marker": pair.marker, "state": pair.state, "note": pair.note}
    entry["before"] = before
    if entry["op"] == "link":
        dropped = [pair for pair in result.pairs if pair.marker == entry["marker"]
                   and pair.photo != entry["photo"] and not pair.excluded]
        if dropped:
            entry["dropped"] = [{"photo": pair.photo, "marker": pair.marker, "state": pair.state, "note": pair.note}
                                for pair in dropped]
    return replace(result, edits=[*result.edits, entry])


def exclude_pairs(matches, names, time):
    """Leave out the sticker pairs belonging to the excluded photo points."""
    if matches is None:
        return None
    revised = matches
    for pair in matches.pairs:
        if pair.photo in names and not pair.excluded:
            revised = change_match(revised, "exclude", pair.photo, marker=pair.marker,
                                   reason="Photogrammetry point left out", time=time)
    return revised
