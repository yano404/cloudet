"""Rebuild photogrammetry points and sticker pairs from their saved actions."""

from dataclasses import dataclass, replace
from datetime import date

from cloudet.data.files import FileVersion, project_writer
from cloudet.data.formats import MATCHES, PHOTOGRAMMETRY, load_payload
from cloudet.data.operations.operation_history import PROJECT_SEED
from cloudet.data.operations.operation_replay import OperationUnavailable, replay_operations
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.photo_edits import EDIT_PHOTOGRAMMETRY, IMPORT_PHOTOGRAMMETRY, TableChangedMeanwhile, apply_photo_rows
from cloudet.data.photo_matches import (
    MatchResult, load_matches, matches_from_document, matches_path, matching_state_version, save_matches,
)
from cloudet.data.photogrammetry import (
    PhotoSet, photogrammetry_from_payload, photogrammetry_path, photogrammetry_payload,
    photogrammetry_update_paths, photogrammetry_values_version, save_photogrammetry,
)
from cloudet.register.pair_edits import OPS, MatchEditTime, change_match, exclude_pairs
from cloudet.register.photo_matching import replay_matching


MATCH_COMPUTE = "register.match.compute"
EXCLUDE_PHOTOGRAMMETRY = "register.photo.exclude"
MATCH_EDITS = frozenset(f"register.match.{name}" for name in OPS)


@dataclass(frozen=True)
class RegistrationPhotos:
    """The photo table and its sticker matching as of one operation."""

    table: dict | None = None
    matches: MatchResult | None = None


def _is_photo_table_action(operation):
    return operation.kind in (IMPORT_PHOTOGRAMMETRY, EDIT_PHOTOGRAMMETRY)


def is_photo_registration_action(operation):
    """Recognize recorded changes to photo points or their sticker matching."""
    return _writes_photo_table(operation) or _writes_matching(operation)


def photo_registration_action_label(operation):
    """Name the action as it appears in the project menu."""
    if operation.kind == EXCLUDE_PHOTOGRAMMETRY:
        return "Photogrammetry exclusion"
    if _writes_matching(operation):
        return "Sticker matching"
    return "Import photogrammetry" if operation.kind == IMPORT_PHOTOGRAMMETRY else "Edit photogrammetry points"


def _writes_matching(operation):
    return operation.kind in MATCH_EDITS or operation.kind in (MATCH_COMPUTE, EXCLUDE_PHOTOGRAMMETRY)


def _writes_photo_table(operation):
    return _is_photo_table_action(operation) or operation.kind == EXCLUDE_PHOTOGRAMMETRY


def replay_photo_registration(history):
    """Apply photo points and pair actions from the initial project state."""
    history = history.for_replay(lambda operation: operation.kind in _PHOTO_ACTIONS)
    return replay_operations(RegistrationPhotos(), history, _PHOTO_ACTIONS)


def _read_points(path, document):
    return None if document is None else photogrammetry_from_payload(path, document)


def _photo_baseline(_previous, operation):
    records = operation.values.get("register", {})
    matches = records.get(MATCHES.name)
    return RegistrationPhotos(records.get(PHOTOGRAMMETRY.name),
                              None if matches is None else matches_from_document(matches))


def _imported_table(state, operation):
    return replace(state, table=operation.values["points"])


def _edited_table(state, operation):
    document = state.table
    if document is None:
        document = photogrammetry_payload(PhotoSet([]))
    points = {point["name"]: point for point in document["points"]}
    edits = operation.values["changes"]
    for edit in edits:
        name, value = edit["target"], edit["after"]
        if value is None:
            if name not in points:
                raise OperationUnavailable(f"No photogrammetry point named {name}.")
            del points[name]
        else:
            points[name] = {"name": name, **value}
    order = operation.values.get("order", tuple(points))
    if set(order) != set(points) or len(order) != len(points):
        raise OperationUnavailable("The photogrammetry table has different points.")
    updated = {**document, "points": [points[name] for name in order], "edits": [*document.get("edits", ()), *edits]}
    if "sigma_mm" in operation.values:
        updated.pop("sigma_mm", None)
        if operation.values["sigma_mm"] is not None:
            updated["sigma_mm"] = operation.values["sigma_mm"]
    return replace(state, table=updated)


def _order_photo_points(points, order):
    by_name = {point.name: point for point in points.points}
    if len(order) != len(by_name) or set(order) != by_name.keys():
        raise OperationUnavailable("The recorded photo order contains different points.")
    return PhotoSet([by_name[name] for name in order], sigma_mm=points.sigma_mm)


def _excluded_points(state, operation):
    document = state.table
    base = _read_points(PHOTOGRAMMETRY.name, document)
    flags = operation.values["use"]
    if base is None or not flags.keys() <= {point.name for point in base.points}:
        raise OperationUnavailable("The selected photogrammetry points are unavailable.")
    if (order := operation.values.get("previous_order")) is not None:
        base = _order_photo_points(base, order)
    points = [replace(point, use=flags[point.name]) if point.name in flags else point for point in base.points]
    revised, edits = apply_photo_rows(base, [], points, at=operation.created, why="set use by hand")
    table = photogrammetry_payload(revised, edits=[*document.get("edits", ()), *edits])
    time = _edit_time(operation)
    _require_prior_matching(state.matches, operation.values)
    matches = exclude_pairs(state.matches, flags, time)
    if matches is not None and "pairs_after" in operation.values:
        notes = {(row["photo"], row["marker"]): row["note"] for row in operation.values["pairs_after"]}
        matches = replace(matches, pairs=[replace(pair, note=notes.get((pair.photo, pair.marker), pair.note))
                                         for pair in matches.pairs])
    return RegistrationPhotos(table, matches)


def _edit_time(operation):
    values = operation.values
    day = values.get("day", operation.created[:10])
    return MatchEditTime(values.get("at", operation.created), day)


def apply_match_edit(previous, operation):
    """Apply the recorded coordinates and decision to the matching in effect."""
    photo = operation.targets[0].removeprefix("photo:")
    values = operation.values
    return change_match(previous, operation.kind.rsplit(".", 1)[-1], photo, marker=values.get("marker"),
                        reason=values["reason"], reason_required=values.get("reason_required", True),
                        photo_xyz=values.get("photo_xyz"), distance_mm=values.get("distance_mm"),
                        time=_edit_time(operation))


def _require_prior_matching(matches, values):
    if "matching_version" in values and matching_state_version(matches) != values["matching_version"]:
        raise OperationUnavailable("The matching that preceded this edit is unavailable.")


def _replayed_matching(state, operation):
    values = operation.values
    older = values.get("matching")
    _require_prior_matching(state.matches, values)
    try:
        if older is not None:
            previous = older["before"]
            if matching_state_version(state.matches) != matching_state_version(
                    None if previous is None else matches_from_document(previous)):
                raise OperationUnavailable("The matching that preceded this edit is unavailable.")
            result = matches_from_document(older["after"])
        elif operation.kind == MATCH_COMPUTE:
            if not {"settings", "stickers", "photos", "pairs", "at"} <= values.keys():
                raise OperationUnavailable("The measurements used by this older matching were not recorded.")
            result = replay_matching(values, state.matches)
        elif state.matches is not None:
            result = apply_match_edit(state.matches, operation)
        else:
            raise OperationUnavailable("The matching to change is unavailable.")
    except ValueError as error:
        raise OperationUnavailable(str(error)) from error
    return replace(state, matches=result)


def exclude_points_and_pairs(root, names, *, expected_version):
    """Commit the exclusion of photo points and their pairs together."""
    names = tuple(dict.fromkeys(names))
    path = photogrammetry_path(root)
    with project_writer(root):
        if expected_version is not None and FileVersion.at_path(path) != expected_version:
            raise TableChangedMeanwhile("The photogrammetry points changed. Select the points again.")
        if not path.is_file():
            return None
        table = load_payload(path, PHOTOGRAMMETRY)
        points = _read_points(path, table)
        if not any(point.use and point.name in names for point in points.points):
            return None
        state = RegistrationPhotos(table, load_matches(root))
        action = record_operation(EXCLUDE_PHOTOGRAMMETRY, targets=tuple(f"photo:{name}" for name in names), values={
            "use": dict.fromkeys(names, False), "previous_order": [point.name for point in points.points],
            "previous_photo_version": photogrammetry_values_version(points),
            "matching_version": matching_state_version(state.matches), "day": date.today().isoformat(),
        })
        updated = _excluded_points(state, action)
        paths = list(photogrammetry_update_paths(root))
        if updated.matches is not state.matches:
            paths.append(matches_path(root))
        with publish_project_actions(root, (action,), paths) as provenance:
            save_photogrammetry(root, _read_points(path, updated.table), edits=updated.table.get("edits"),
                                inputs=(provenance,))
            if matches_path(root) in paths:
                save_matches(root, updated.matches, inputs=(provenance,))


_PHOTO_ACTIONS = {
    PROJECT_SEED: _photo_baseline,
    IMPORT_PHOTOGRAMMETRY: _imported_table,
    EDIT_PHOTOGRAMMETRY: _edited_table,
    EXCLUDE_PHOTOGRAMMETRY: _excluded_points,
    MATCH_COMPUTE: _replayed_matching,
    **dict.fromkeys(MATCH_EDITS, _replayed_matching),
}
