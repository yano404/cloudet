"""Run current photo operations in sequence for round-trip tests."""

from dataclasses import replace

from cloudet.data.formats import MATCHES, PHOTOGRAMMETRY
from cloudet.data.operations.operation_history import PROJECT_SEED
from cloudet.data.operations.operation_replay import OperationUnavailable, replay_operations
from cloudet.data.operations.photo_commands import (
    EXCLUDE_PHOTOGRAMMETRY, MATCH_COMPUTE, MATCH_EDITS, MATCH_LINK, require_photo_registration_operation,
)
from cloudet.data.photo_edits import EDIT_PHOTOGRAMMETRY, IMPORT_PHOTOGRAMMETRY
from cloudet.data.photo_matches import matches_from_document
from cloudet.data.photogrammetry import PhotoSet, photogrammetry_from_payload, photogrammetry_payload
from cloudet.data.record_validation import require_photo_value_types
from cloudet.data.records import InvalidRecord
from cloudet.register.photo_history import RegistrationPhotos, _excluded_points, _require_prior_matching, apply_match_edit
from cloudet.register.photo_matching import PhotoMatchOptions, match_auto, match_from_pairs

def replay_photo_registration(history):
    """Apply photo points and pair actions from the initial project state."""
    history = history.for_replay(lambda operation: operation.kind in _PHOTO_ACTIONS)
    return replay_operations(RegistrationPhotos(), history, dict.fromkeys(_PHOTO_ACTIONS, _replay_photo_step))


def _replay_photo_step(state, operation):
    try:
        return _PHOTO_ACTIONS[operation.kind](state, operation)
    except InvalidRecord as error:
        raise OperationUnavailable(str(error)) from error


def _checked_table(document):
    if document is not None:
        try:
            require_photo_value_types(document)
        except ValueError as error:
            raise OperationUnavailable(str(error)) from error
    return document


def _photo_baseline(_previous, operation):
    records = operation.values.get("register", {})
    matches = records.get(MATCHES.name)
    return RegistrationPhotos(_checked_table(records.get(PHOTOGRAMMETRY.name)),
                              None if matches is None else matches_from_document(matches))


def _imported_table(state, operation):
    return replace(state, table=_checked_table(operation.values["points"]))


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
    return replace(state, table=_checked_table(updated))


def _replayed_matching(state, operation):
    values = operation.values
    try:
        if operation.kind == MATCH_COMPUTE:
            require_photo_registration_operation(operation)
            _require_prior_matching(state.matches, values)
            options = PhotoMatchOptions(**values["settings"])
            stickers, photos = dict(values["stickers"]), dict(values["photos"])
            if values["pairs"]:
                result = match_from_pairs(stickers, photos, values["pairs"], options=options,
                                          previous=state.matches, at=values["at"])
            else:
                result = match_auto(stickers, photos, options=options, previous=state.matches)
        elif state.matches is not None:
            points = (photogrammetry_from_payload(PHOTOGRAMMETRY.name, state.table)
                      if operation.kind == MATCH_LINK and state.table is not None else None)
            result = apply_match_edit(state.matches, operation, points=points)
        else:
            raise OperationUnavailable("The matching to change is unavailable.")
    except (KeyError, TypeError, ValueError) as error:
        raise OperationUnavailable(str(error)) from error
    return replace(state, matches=result)


_PHOTO_ACTIONS = {
    PROJECT_SEED: _photo_baseline,
    IMPORT_PHOTOGRAMMETRY: _imported_table,
    EDIT_PHOTOGRAMMETRY: _edited_table,
    EXCLUDE_PHOTOGRAMMETRY: _excluded_points,
    MATCH_COMPUTE: _replayed_matching,
    **dict.fromkeys(MATCH_EDITS, _replayed_matching),
}
