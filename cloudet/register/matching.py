"""Edit or exclude the pairing of a photogrammetry point and a sticker."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cloudet.data.files import project_writer
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.markers import load_markers
from cloudet.data.photo_matches import MatchPair, load_matches, matches_path, matching_state_version, pair_input_problem, save_matches
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.registration_files import load_transforms
from cloudet.register.pair_edits import MatchEditTime
from cloudet.register.photo_history import apply_match_edit, undo_photo_registration
from cloudet.register.photo_matching import llp_sticker_points, match_project

__all__ = ["change_project_match", "edit_project_match", "rematch_project"]


def rematch_project(root, params, *, near_mm=None):
    """Calculate matching and identify the saved action the operator can undo."""
    with project_writer(root):
        matches = match_project(root, params, near_mm=near_mm)
        identity = read_operation_history(root).operations[-1].identity
    return matches, _undo_match(identity)


def _undo_match(identity):
    def undo(root):
        return undo_photo_registration(root, identity).matches
    return undo


def edit_project_match(root, op, photo, *, reason, marker=None, reason_required=True):
    """Write a hand edit, refusing a link to measurements that no longer match."""
    with project_writer(root):
        matches = load_matches(root)
        position, distance = _validated_pair_measurement(root, matches, op, photo, marker)
        time = MatchEditTime.now()
        operation = record_operation(f"register.match.{op}", targets=(f"photo:{photo}",), values={
            "marker": marker, "reason": reason, "reason_required": reason_required,
            "photo_xyz": position, "distance_mm": distance, "day": time.day, "at": time.at,
            "matching_version": matching_state_version(matches),
        })
        updated = apply_match_edit(matches, operation)
        with publish_project_actions(root, (operation,), (matches_path(root),)) as provenance:
            save_matches(root, updated, inputs=(provenance,))
    return updated, _undo_match(operation.identity)


def _validated_pair_measurement(root, matches, operation, photo, marker):
    if matches is None:
        raise ValueError("no matches yet (Match to stickers first)")
    if operation == "link" and marker:
        return _measure_link(root, matches, MatchPair(photo, marker), require_placement=True)
    if operation == "include":
        pair = next((row for row in matches.pairs if row.photo == photo and marker in (None, row.marker)), None)
        if pair is not None:
            _measure_link(root, matches, pair)
    return None, None


def _measure_link(root, matches, pair, *, require_placement=False):
    # Layout uses the matching calculation to place stickers; defer the geometry dependencies.
    from cloudet.register.match_layout import pair_distance, photo_in_alignment
    from cloudet.register.object_report_inputs import photogrammetry_similarity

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
