"""Publish edited timeline actions and their updated Measure records together."""

from dataclasses import dataclass
from pathlib import Path

from cloudet.data.face_acquisition import adopt_cached_face_acquisition, face_acquisition_path, load_face_acquisition
from cloudet.data.files import json_digest, project_writer, remove_file
from cloudet.data.object_storage import (
    load_objects, object_catalogue_payload, objects_from_payload, objects_path, store_catalogue_projection,
)
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import replay_catalogue_operations
from cloudet.data.operations.operation_controls import (
    DELETE_OPERATION, EDIT_OPERATION, SUPPRESS_OPERATION, is_timeline_change,
)
from cloudet.data.operations.operation_history import OperationHistory, read_operation_history
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.operations.operation_updates import publish_operations, record_operation, record_operation_undo
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.records import previous_record_path
from cloudet.data.registration_files import load_registration
from cloudet.data.survey.paths import result_path, SURVEY_RECIPE
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.recipe_files import require_recipe_projection, store_recipe_projection
from cloudet.measure.recipe_operations import replay_recipe
from cloudet.measure.survey_reads import RecipeLocation
from cloudet.measure.survey_workflow import run_survey
from cloudet.measure.timeline import is_find_action, is_measure_action, timeline_find_key
from cloudet.measure.timeline_retarget import require_timeline_action, timeline_replacement_values


@dataclass(frozen=True)
class TimelineChangeResult:
    """The active catalogue and fitness after a confirmed timeline change."""

    objects: Objects
    record: object
    skipped: int


@dataclass(frozen=True)
class _TimelineProjection:
    document: dict
    objects: Objects
    recipe: dict
    result_key: str | None
    skipped: int


def change_measure_action(root, version, identity, kind, values=None):
    """Apply a confirmed timeline edit to the version the operator examined."""
    root = Path(root).resolve(strict=True)
    with project_writer(root):
        history, action = require_timeline_action(root, version, identity)
        if not is_measure_action(action):
            raise InvalidMeasurement("The Measure action is no longer on the timeline.")
        if kind not in (DELETE_OPERATION, EDIT_OPERATION, SUPPRESS_OPERATION):
            raise InvalidMeasurement("Choose a timeline edit, suppression or deletion.")
        change = record_operation(kind, targets=(identity,), values=values)
        return _commit_timeline_change(root, history, change)


def retarget_measure_action(root, version, identity, location, destination):
    """Replay the action with a different operand and save the revised timeline."""
    root = Path(root).resolve(strict=True)
    with project_writer(root):
        history, action = require_timeline_action(root, version, identity)
        values = timeline_replacement_values(root, history, action, location, destination)
        edit = record_operation(EDIT_OPERATION, targets=(identity,), values=values)
        return _commit_timeline_change(root, history, edit)


def undo_measure_action(root, identity):
    """Put a timeline change back, or undo the selected explicit Find."""
    root = Path(root).resolve(strict=True)
    with project_writer(root):
        history = read_operation_history(root) or OperationHistory()
        undo = record_operation_undo(history, identity, _can_undo_timeline)
        return _commit_timeline_change(root, history, undo)


def _can_undo_timeline(operation):
    return is_find_action(operation) or is_timeline_change(operation)


def _project_timeline(root, history, objects, adjustment):
    catalogue = replay_catalogue_operations(history)
    document = catalogue.state or object_catalogue_payload(objects)
    catalogue_objects = objects_from_payload(document, objects_path(root).parent)
    faces = {face.id for _, face in catalogue_objects.faces()}
    recipe = replay_recipe(history, faces)
    skipped = sum(outcome.status is OperationStatus.UNAVAILABLE for outcome in (*catalogue.outcomes, *recipe.outcomes))
    return _TimelineProjection(document, catalogue_objects, recipe.state, timeline_find_key(history, adjustment), skipped)


def _commit_timeline_change(root, history, operation):
    adjusted = active_adjustment_id(root, load_registration(root))
    objects = load_objects(root) or Objects()
    before = _project_timeline(root, history, objects, adjusted)
    revised = OperationHistory((*history.operations, operation))
    after = _project_timeline(root, revised, objects, adjusted)
    targets = []
    catalogue_changed = json_digest(before.document) != json_digest(after.document)
    if catalogue_changed:
        if json_digest(object_catalogue_payload(objects)) != json_digest(before.document):
            raise InvalidMeasurement("The catalogue has changes outside the saved actions. Read it again before editing.")
        path = objects_path(root)
        targets.extend((path, previous_record_path(path)))
    location = RecipeLocation.capture(root / SURVEY_RECIPE)
    recipe_changed = before.recipe != after.recipe
    if recipe_changed:
        if not location.target.is_relative_to(root):
            raise InvalidMeasurement("The project recipe points outside the project.")
        if before.recipe:
            require_recipe_projection(location.target, before.recipe, history)
        targets.extend((location.target, previous_record_path(location.target)))
    find_changed = adjusted is not None and before.result_key != after.result_key
    if find_changed:
        _require_find_result(root, adjusted, after.result_key)
        targets.append(face_acquisition_path(root, adjusted))
    refit = adjusted is not None and (catalogue_changed or recipe_changed or find_changed)
    if refit:
        targets.append(result_path(root, adjusted))
    with publish_operations(root, history, (operation,), tuple(targets)) as provenance:
        if catalogue_changed:
            store_catalogue_projection(root, after.document, inputs=(provenance,))
        if recipe_changed:
            location.require_current()
            store_recipe_projection(root, location.target, after.recipe, provenance)
        if find_changed:
            _select_find_result(root, adjusted, after.result_key)
        if refit:
            run_survey(root)
    return TimelineChangeResult(load_objects(root) or Objects(), load_active_survey(root), after.skipped)


def _require_find_result(root, adjustment, key):
    if key is not None and load_face_acquisition(root, adjustment, listing=True, result_key=key) is None:
        raise InvalidMeasurement("The saved Find result is unavailable. Run Find again before changing its history.")


def _select_find_result(root, adjustment, key):
    if key is None:
        remove_file(face_acquisition_path(root, adjustment))
    else:
        adopt_cached_face_acquisition(root, adjustment, key)
