"""Edit or exclude the pairing of a photogrammetry point and a sticker."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from cloudet.data.files import project_writer
from cloudet.data.photo_matches import MatchPair, MatchResult, load_matches, save_matches

__all__ = ["OPS", "candidates", "change_match", "change_project_match"]

OPS = ("link", "exclude", "include", "unlink")


def _note(op: str, reason: str, required: bool = True) -> str:
    reason = str(reason or "").strip()
    if not reason and required:
        raise ValueError("say why (a reason is required for a change made by hand)")
    return f"{date.today().isoformat()} {op}" + (f": {reason}" if reason else "")


def change_match(res: MatchResult, op: str, photo: str, *, reason: str, marker: str | None = None,
                 photo_xyz=None, distance_mm: float | None = None, reason_required: bool = True) -> MatchResult:
    """``res`` with one hand change (nothing else changed); refused (ValueError) when it would break one point —
    one sticker or has nothing to act on."""
    if op not in OPS:
        raise ValueError(f"unknown change {op!r}")
    note = _note(op, reason, reason_required)
    pairs = list(res.pairs)
    mine = [p for p in pairs if p.photo == photo and (op == "link" or marker is None or p.marker == marker)]
    res = _recorded(res, op, photo, marker, mine, reason)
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


def _recorded(res: MatchResult, op: str, photo: str, marker, mine, reason: str) -> MatchResult:
    """``res`` with the change appended to its history: what the point's pair was before (marker, state, note)."""
    before = None if not mine else {"marker": mine[0].marker, "state": mine[0].state, "note": mine[0].note}
    entry = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "op": op, "photo": photo,
             "marker": marker if op == "link" else (mine[0].marker if mine else None), "before": before,
             "reason": str(reason).strip()}
    if op == "link":  # a pair of that sticker with another point is dropped too: said
        others = [p for p in res.pairs if p.marker == marker and p.photo != photo and not p.excluded]
        if others:
            entry["dropped"] = [{"photo": p.photo, "marker": p.marker, "state": p.state, "note": p.note} for p in others]
    return replace(res, edits=[*res.edits, entry])


@dataclass(frozen=True)
class StickerMatchEdit:
    """The matching records immediately before and after an edit."""

    before: MatchResult
    after: MatchResult
    photo: str

    def undo(self, root):
        """Restore the previous pairing, keeping the history of actions."""
        with project_writer(root):
            current = load_matches(root)
            if current is None or replace(current, edits=[]) != replace(self.after, edits=[]):
                raise ValueError("The sticker matching changed after this edit.")
            history = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "op": "undo",
                       "photo": self.photo, "reason": "Undid a manual sticker match edit"}
            save_matches(root, replace(self.before, edits=[*current.edits, history]))


def edit_project_match(root, op, photo, *, reason, marker=None, reason_required=True) -> StickerMatchEdit:
    """Write a hand edit in one lock, with the records needed to undo it."""
    with project_writer(root):
        before = load_matches(root)
        if before is None:
            raise ValueError("no matches yet (Match to stickers first)")
        xyz, distance = _link_geometry(root, before, photo, marker) if op == "link" else (None, None)
        after = change_match(before, op, photo, reason=reason, marker=marker,
                             photo_xyz=xyz, distance_mm=distance, reason_required=reason_required)
        save_matches(root, after)
    return StickerMatchEdit(before, after, photo)


def _link_geometry(root, matches, photo, sticker):
    from cloudet.data.markers import load_markers
    from cloudet.data.photogrammetry import load_photogrammetry
    from cloudet.data.registration_files import load_transforms
    from cloudet.register.match_layout import photo_in_alignment
    from cloudet.register.object_inputs_view import photogrammetry_similarity
    from cloudet.register.photo_matching import llp_sticker_points

    points = load_photogrammetry(root)
    point = None if points is None else points.get(photo)
    if point is None:
        raise ValueError(f"no photogrammetry point {photo!r}")
    xyz = np.asarray(point.xyz, float)
    markers = load_markers(root)
    try:
        transforms = load_transforms(root)
    except (OSError, ValueError, KeyError):
        transforms = None
    placed = llp_sticker_points(markers, transforms) if markers is not None and transforms else {}
    if sticker not in placed:
        raise ValueError(f"{sticker} is not a registered sticker")
    position = photo_in_alignment(xyz, matches, photogrammetry_similarity(Path(root)))
    distance = float(np.linalg.norm(position - placed[sticker]))
    return xyz, distance


def change_project_match(root: str | Path, op: str, photo: str, *, reason: str, marker: str | None = None,
                         reason_required: bool = True):
    """Save a hand change, measuring new links in the current alignment frame."""
    return edit_project_match(root, op, photo, reason=reason, marker=marker, reason_required=reason_required).after


def candidates(root: str | Path, photo: str, k: int = 8) -> list[tuple[str, float]]:
    """The registered stickers nearest to photogrammetry point ``photo`` (moved by the matching's similarity):
    [(sticker, mm)], nearest first; [] without a registration or matches."""
    from cloudet.data.markers import load_markers
    from cloudet.register.photo_matching import llp_sticker_points
    from cloudet.data.photo_matches import load_matches
    from cloudet.data.photogrammetry import load_photogrammetry
    from cloudet.data.registration_files import load_transforms

    res, pts, markers = load_matches(root), load_photogrammetry(root), load_markers(root)
    pt = None if pts is None else pts.get(photo)
    try:
        T = load_transforms(root)
    except (OSError, ValueError, KeyError):
        T = None
    if res is None or pt is None or markers is None or not T:
        return []
    llp = llp_sticker_points(markers, T)
    x = res.similarity.apply(np.asarray(pt.xyz, float)[None])[0]
    d = sorted((float(np.linalg.norm(np.asarray(v) - x)), m) for m, v in llp.items())
    return [(m, dist) for dist, m in d[:k]]
