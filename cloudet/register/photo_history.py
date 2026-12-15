"""Rebuild the photogrammetry table from its saved registration operations."""

from dataclasses import replace

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import remove_file
from cloudet.data.formats import PHOTOGRAMMETRY, validate_payload
from cloudet.data.operations.operation_history import PROJECT_SEED
from cloudet.data.operations.operation_replay import OperationUnavailable, replay_operations
from cloudet.data.operations.operation_updates import publish_operations, undo_operation
from cloudet.data.photo_edits import EDIT_PHOTOGRAMMETRY, IMPORT_PHOTOGRAMMETRY, apply_photo_rows
from cloudet.data.photogrammetry import (
    PhotoSet, load_photogrammetry, photogrammetry_from_payload, photogrammetry_path, photogrammetry_payload,
    photogrammetry_update_paths, save_photogrammetry,
)
from cloudet.data.records import previous_record_path, read_record


def is_photo_table_action(operation):
    """Recognize operations that replace or edit the table's coordinates."""
    return operation.kind in (IMPORT_PHOTOGRAMMETRY, EDIT_PHOTOGRAMMETRY)


def photo_table_action_label(operation):
    """Name the action as it appears in the project menu."""
    return "Import photogrammetry" if operation.kind == IMPORT_PHOTOGRAMMETRY else "Edit photogrammetry points"


def undo_photo_table_action(root, identity):
    """Remove one table action and publish the resulting points and Undo together."""
    with undo_operation(root, identity, is_photo_table_action) as undo:
        latest = undo.history.latest_undo_candidate()
        if latest is None or latest.identity != identity:
            raise CalculationRefused("The latest recorded action changed. Choose Undo again.")
        path = photogrammetry_path(root)
        current = replay_photo_table(undo.history)
        undo.require_applied(current.outcomes, "The photogrammetry edit did not apply to these points.")
        expected = _read_points(path, current.state)
        saved = load_photogrammetry(root)
        matches = saved == expected if _table_order_known(undo.history) else _same_points(saved, expected)
        if not matches:
            raise CalculationRefused("The photogrammetry points changed outside the recorded operations.")
        revised = undo.revised
        restored = replay_photo_table(revised)
        points = _read_points(path, restored.state)
        if points is not None and not _table_order_known(revised):
            predecessor = revised.latest_action(_writes_photo_table)
            points = _restore_point_order(path, points, undo.original.values.get("previous_order"), predecessor)
        with publish_operations(root, undo.history, (undo.reversal,), photogrammetry_update_paths(root)) as provenance:
            if points is None:
                remove_file(path)
            else:
                save_photogrammetry(root, points, edits=restored.state.get("edits"), inputs=(provenance,))
    return points


def replay_photo_table(history):
    """Apply the recorded input, coordinate edits and exclusions in file order."""
    history = history.for_replay(lambda operation: operation.kind in _PHOTO_ACTIONS)
    return replay_operations(None, history, _PHOTO_ACTIONS)


def _read_points(path, document):
    return None if document is None else photogrammetry_from_payload(path, document)


def _table_order_known(history):
    action = history.latest_action(is_photo_table_action)
    return action is None or action.kind == IMPORT_PHOTOGRAMMETRY or "order" in action.values


def _same_points(first, second):
    if first is None or second is None:
        return first is second
    return (first.sigma_mm == second.sigma_mm and
            {point.name: point for point in first.points} == {point.name: point for point in second.points})


def _writes_photo_table(operation):
    return operation.kind != PROJECT_SEED and operation.kind in _PHOTO_ACTIONS


def _restore_point_order(path, points, order, predecessor):
    if order is None:
        prior = _read_predecessor_backup(previous_record_path(path), predecessor)
        if _same_points(prior, points):
            return prior
    else:
        by_name = {point.name: point for point in points.points}
        if len(order) == len(by_name) and set(order) == by_name.keys():
            return PhotoSet([by_name[name] for name in order], sigma_mm=points.sigma_mm)
    raise CalculationRefused("The earlier photogrammetry point order could not be verified. The table was kept.")


def _read_predecessor_backup(path, predecessor):
    if predecessor is None:
        return None
    try:
        record = read_record(path, PHOTOGRAMMETRY)
    except FileNotFoundError:
        return None
    if not any(item["role"] == "operations" and item.get("operation") == predecessor.identity
               for item in record["inputs"]):
        return None
    payload = validate_payload(path, PHOTOGRAMMETRY, record["body"], units=record["units"], version=record["version"])
    return _read_points(path, payload)


def _photo_baseline(_document, operation):
    return operation.values.get("register", {}).get(PHOTOGRAMMETRY.name)


def _imported_table(_document, operation):
    return operation.values["points"]


def _edited_table(document, operation):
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
    return updated


def _excluded_points(document, operation):
    base = _read_points(PHOTOGRAMMETRY.name, document)
    flags = operation.values["use"]
    if base is None or not flags.keys() <= {point.name for point in base.points}:
        raise OperationUnavailable("The selected photogrammetry points are unavailable.")
    points = [replace(point, use=flags[point.name]) if point.name in flags else point for point in base.points]
    revised, edits = apply_photo_rows(base, [], points, at=operation.created, why="set use by hand")
    return photogrammetry_payload(revised, edits=[*document.get("edits", ()), *edits])


_PHOTO_ACTIONS = {
    PROJECT_SEED: _photo_baseline,
    IMPORT_PHOTOGRAMMETRY: _imported_table,
    EDIT_PHOTOGRAMMETRY: _edited_table,
    "register.photo.exclude": _excluded_points,
}
