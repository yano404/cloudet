"""Edit or exclude the pairing of a photogrammetry point and a sticker."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np

from cloudet.data.files import project_writer, remove_file
from cloudet.data.operations.operation_updates import publish_authored_operation, record_operation
from cloudet.data.markers import load_markers
from cloudet.data.photo_edits import set_point_use
from cloudet.data.photo_matches import MatchPair, MatchResult, load_matches, matches_path, pair_input_problem, save_matches
from cloudet.data.photogrammetry import load_photogrammetry, photogrammetry_update_paths
from cloudet.data.project_updates import project_update
from cloudet.data.registration_files import load_transforms

__all__ = ["OPS", "change_match", "change_project_match", "edit_project_match", "rematch_project"]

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


def _restore_matches(before, after, photo, root):
    """Restore the previous pairing, keeping the history of actions."""
    with project_writer(root):
        current = load_matches(root)
        if current is None or replace(current, edits=[]) != replace(after, edits=[]):
            raise ValueError("The sticker matching changed after this edit.")
        record = matches_path(root)
        targets = () if photo is None else (f"photo:{photo}",)
        operation = record_operation("register.match.undo", targets=targets)
        with publish_authored_operation(root, operation, (record,)):
            if before is None:
                remove_file(record)
                return
            history = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "op": "undo",
                       "photo": photo, "reason": "Undid a sticker match edit"}
            restored = replace(before, edits=[*current.edits, history])
            save_matches(root, restored)
        return restored


def rematch_project(root, params, *, near_mm=None):
    """Run automatic matching and keep the preceding matches for Undo."""
    # Load the matcher or placed geometry only for the operation that uses it.
    from cloudet.register.photo_matching import match_project

    with project_writer(root):
        before = load_matches(root)
        after = match_project(root, params, near_mm=near_mm, authored=True)
    return after, partial(_restore_matches, before, after, None)


@dataclass(frozen=True)
class PairPublication:
    """The matching and photo records on each side of one saved edit."""

    previous_matches: MatchResult | None
    matches: MatchResult | None
    previous_points: dict
    points: dict


def publish_pair_edit(root, change, *, photo_use=None, expected_photo_version=None, expected_points=None, operation=None):
    """Read, check and save the requested pair and photo changes under one writer lock."""
    with project_writer(root):
        previous_matches = load_matches(root)
        matches = change(previous_matches)
        paths = []
        if photo_use:
            paths.extend(photogrammetry_update_paths(root))
        if matches is not previous_matches:
            paths.append(matches_path(root))
        previous_points, points = {}, {}
        if operation is not None:
            transaction = publish_authored_operation(root, operation, paths)
        else:
            transaction = project_update(root, paths) if len(paths) > 1 else nullcontext()
        with transaction:
            if photo_use:
                previous_points, points = set_point_use(root, photo_use, expected_version=expected_photo_version,
                                                       expected_points=expected_points)
            if matches is not previous_matches:
                save_matches(root, matches)
        return PairPublication(previous_matches, matches, previous_points, points)


def edit_project_match(root, op, photo, *, reason, marker=None, reason_required=True):
    """Write a hand edit, refusing a link to measurements that no longer match."""
    change = partial(_change_saved_pair, root, op, photo, marker, reason, reason_required)
    operation = record_operation(f"register.match.{op}", targets=(f"photo:{photo}",),
                                 values={"marker": marker, "reason": reason})
    publication = publish_pair_edit(root, change, operation=operation)
    return publication.matches, partial(_restore_matches, publication.previous_matches, publication.matches, photo)


def _change_saved_pair(root, operation, photo, marker, reason, required, matches):
    if matches is None:
        raise ValueError("no matches yet (Match to stickers first)")
    position, distance = None, None
    if operation == "link" and marker:
        position, distance = _measure_link(root, matches, MatchPair(photo, marker), require_placement=True)
    elif operation == "include":
        pair = next((row for row in matches.pairs if row.photo == photo and marker in (None, row.marker)), None)
        if pair is not None:
            _measure_link(root, matches, pair)
    return change_match(matches, operation, photo, reason=reason, marker=marker,
                        photo_xyz=position, distance_mm=distance, reason_required=required)


def _measure_link(root, matches, pair, *, require_placement=False):
    # Layout uses the matching calculation to place stickers; defer the geometry dependencies.
    from cloudet.register.match_layout import pair_distance, photo_in_alignment
    from cloudet.register.object_report_inputs import photogrammetry_similarity
    from cloudet.register.photo_matching import llp_sticker_points

    points = load_photogrammetry(root)
    point = None if points is None else points.get(pair.photo)
    if point is not None and not point.use:
        raise ValueError("The point is left out; use it again or Undo")
    markers = load_markers(root)
    usable = set() if markers is None else {row.marker for row in markers.used() if row.kind == "sticker"}
    if problem := pair_input_problem(pair, point, usable):
        raise ValueError(f"Cannot use this pair: {problem}. Check its measurements, then use Match to stickers.")
    try:
        transforms = load_transforms(root)
    except (OSError, ValueError, KeyError):
        transforms = None
    placed = llp_sticker_points(markers, transforms) if transforms else {}
    if pair.marker not in placed:
        if require_placement:
            raise ValueError(f"{pair.marker} is not a registered sticker")
        return point.xyz, None
    position = photo_in_alignment(np.asarray(point.xyz), matches, photogrammetry_similarity(Path(root)))
    distance = float(pair_distance(position, placed[pair.marker]))
    if not np.isfinite(distance):
        raise ValueError(f"Cannot measure the distance between {pair.photo} and {pair.marker}.")
    return point.xyz, distance


def change_project_match(root: str | Path, op: str, photo: str, *, reason: str, marker: str | None = None,
                         reason_required: bool = True):
    """Save a hand change, measuring new links in the current alignment frame."""
    matches, _ = edit_project_match(root, op, photo, reason=reason, marker=marker, reason_required=reason_required)
    return matches
