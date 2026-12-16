"""Apply recorded edits to photogrammetry points and sticker pairs."""

from dataclasses import dataclass, replace
from datetime import date

from cloudet.data.files import FileVersion, project_writer
from cloudet.data.formats import PHOTOGRAMMETRY
from cloudet.data.operations.operation_replay import OperationUnavailable
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.photo_commands import (
    EXCLUDE_PHOTOGRAMMETRY, MATCH_ACTIONS, MATCH_LINK,
    require_photo_registration_operation,
)
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.photo_edits import EDIT_PHOTOGRAMMETRY, IMPORT_PHOTOGRAMMETRY, TableChangedMeanwhile, apply_photo_rows
from cloudet.data.photo_matches import (
    MatchResult, load_matches, matched_photo_problem, matches_path, matching_state_version,
    save_matches,
)
from cloudet.data.photogrammetry import (
    PhotoSet, photogrammetry_from_payload, photogrammetry_path, photogrammetry_payload,
    photogrammetry_update_paths, photogrammetry_values_version, read_photogrammetry_document, save_photogrammetry,
)
from cloudet.register.pair_edits import MatchEditTime, change_match, exclude_pairs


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
    return operation.kind in MATCH_ACTIONS


def _writes_photo_table(operation):
    return _is_photo_table_action(operation) or operation.kind == EXCLUDE_PHOTOGRAMMETRY


def _read_points(path, document):
    return None if document is None else photogrammetry_from_payload(path, document)


def _order_photo_points(points, order):
    by_name = {point.name: point for point in points.points}
    if len(order) != len(by_name) or set(order) != by_name.keys():
        raise OperationUnavailable("The recorded photo order contains different points.")
    return PhotoSet([by_name[name] for name in order], sigma_mm=points.sigma_mm)


def _excluded_points(state, operation):
    require_photo_registration_operation(operation)
    _require_prior_matching(state.matches, operation.values)
    flags = operation.values["use"]
    document = state.table
    base = _read_points(PHOTOGRAMMETRY.name, document)
    if base is None or not flags.keys() <= {point.name for point in base.points}:
        raise OperationUnavailable("The selected photogrammetry points are unavailable.")
    base = _order_photo_points(base, operation.values["previous_order"])
    points = [replace(point, use=flags[point.name]) if point.name in flags else point for point in base.points]
    revised, edits = apply_photo_rows(base, [], points, at=operation.created, why="set use by hand")
    table = photogrammetry_payload(revised, edits=[*document.get("edits", ()), *edits])
    time = _edit_time(operation)
    matches = exclude_pairs(state.matches, flags, time)
    return RegistrationPhotos(table, matches)


def _edit_time(operation):
    values = operation.values
    day = values.get("day", operation.created[:10])
    return MatchEditTime(values.get("at", operation.created), day)


def apply_match_edit(previous, operation, *, points=None):
    """Apply the recorded coordinates and decision to the matching in effect."""
    require_photo_registration_operation(operation)
    _require_prior_matching(previous, operation.values)
    photo = operation.targets[0].removeprefix("photo:")
    values = operation.values
    if operation.kind == MATCH_LINK and points is not None:
        if problem := matched_photo_problem(photo, points.get(photo), values["photo_xyz"]):
            raise OperationUnavailable(problem)
    return change_match(previous, operation.kind.rsplit(".", 1)[-1], photo, marker=values.get("marker"),
                        reason=values["reason"], reason_required=values.get("reason_required", True),
                        photo_xyz=values.get("photo_xyz"), distance_mm=values.get("distance_mm"),
                        time=_edit_time(operation))


def _require_prior_matching(matches, values):
    if matching_state_version(matches) != values["matching_version"]:
        raise OperationUnavailable("The matching that preceded this edit is unavailable.")


def exclude_points_and_pairs(root, names, *, expected_version):
    """Commit the exclusion of photo points and their pairs together."""
    names = tuple(dict.fromkeys(names))
    path = photogrammetry_path(root)
    with project_writer(root):
        if expected_version is not None and FileVersion.at_path(path) != expected_version:
            raise TableChangedMeanwhile("The photogrammetry points changed. Select the points again.")
        if not path.is_file():
            return None
        table = read_photogrammetry_document(path)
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
