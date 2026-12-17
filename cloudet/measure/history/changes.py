"""Publish edited timeline actions and their updated Measure records together."""

from dataclasses import dataclass, replace
from enum import Enum, auto
from pathlib import Path

from cloudet.data.face_acquisition import (
    face_acquisition_path, load_face_acquisition, prepare_acquisition_write,
)
from cloudet.data.files import json_digest, project_reader, project_writer
from cloudet.data.object_storage import (
    catalogue_region_paths, load_objects, object_catalogue_payload, objects_from_payload, objects_path, store_catalogue_projection,
)
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import replay_catalogue_operations
from cloudet.data.operations.catalogue_records import projected_catalogue_regions, read_catalogue_projection
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.operations.operation_updates import publish_operations
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.records import previous_record_path
from cloudet.data.registration_files import load_registration
from cloudet.data.survey.export_preferences import export_preferences_path
from cloudet.data.survey.paths import result_path, SURVEY_RECIPE
from cloudet.data.survey.point_inputs import find_point_receipt
from cloudet.measure.measure_records import load_active_survey
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.recipe_files import require_recipe_projection, store_recipe_projection
from cloudet.data.survey.recipe_operations import replay_recipe
from cloudet.measure.survey_reads import RecipeLocation
from cloudet.measure.survey_workflow import run_survey
from cloudet.data.operations.find_history import (
    derived_find_selection, find_adjustments, is_find_action, pin_revised_find_scope, timeline_find_key,
)
from cloudet.data.operations.inspection_evidence import record_inspection_point_steps
from cloudet.measure.find_recording import select_find_result
from cloudet.measure.history.rows import timeline_rows
from cloudet.measure.history.retarget import (
    prepare_retargeted_find, prepare_timeline_replacement, require_timeline_action,
)


class TimelineCommand(Enum):
    """Changes that can be made to a step in the Measure timeline."""

    EDIT = auto()
    DELETE = auto()
    SUPPRESS = auto()


@dataclass(frozen=True)
class TimelineChangeResult:
    """The active catalogue and fitness after a confirmed timeline change."""

    objects: Objects
    record: object
    skipped: int


@dataclass(frozen=True)
class _TimelineProjection:
    document: dict
    recipe: dict


def change_measure_action(root, version, identity, command: TimelineCommand, values=None, *, cancelled=None):
    """Apply a confirmed timeline edit to the version the operator examined."""
    root = Path(root).resolve(strict=True)
    with project_writer(root):
        history, action = require_timeline_action(root, version, identity)
        if command is TimelineCommand.EDIT and is_find_action(action):
            find_point_receipt(values["values"])
        revised = _changed_step(history, action, command, values)
        return _commit_if_running(root, history, revised, cancelled=cancelled)


def _changed_step(history, action, command, values):
    if command is TimelineCommand.DELETE:
        replacement = None
    elif command is TimelineCommand.EDIT:
        replacement = replace(action, targets=values["targets"], values=values["values"])
        if is_find_action(action):
            replacement = pin_revised_find_scope(action, replacement)
        prefix = history.timeline_prefix(action.identity, include_selected=False)
        replacement = record_inspection_point_steps(prefix, replacement)
    elif command is TimelineCommand.SUPPRESS and type(values.get("suppressed")) is bool:
        replacement = replace(action, suppressed=values["suppressed"])
    else:
        raise InvalidMeasurement("Choose a timeline edit, suppression or deletion.")
    return history.replacing(action.identity, replacement)


def retarget_measure_action(root, version, identity, location, destination, *, cancelled=None):
    """Replay the action with a different operand and save the revised timeline."""
    if not isinstance(location, tuple) or not location:
        raise InvalidMeasurement("Choose an operand to edit.")
    root = Path(root).resolve(strict=True)
    should_stop = cancelled if cancelled is not None else lambda: False
    try:
        with project_reader(root):
            history, action = require_timeline_action(root, version, identity)
            find = None
            if is_find_action(action):
                if location != ("find",):
                    raise InvalidMeasurement("Choose the faces to find.")
                find = prepare_retargeted_find(root, history, action, destination, cancelled=should_stop)
                if find is None:
                    return None
    except InterruptedError:
        if should_stop():
            return None
        raise
    with project_writer(root):
        if should_stop():
            return None
        history, action = require_timeline_action(root, version, identity)
        regions = {}
        if find is None:
            values, regions = prepare_timeline_replacement(root, history, action, location, destination)
        else:
            find.require_find_inputs()
            revised = find.operation
            values = {"targets": list(revised.targets), "values": revised.values}
        updated = _changed_step(history, action, TimelineCommand.EDIT, values)
        acquisition = None if find is None else find.acquisition
        return _commit_if_running(root, history, updated, acquisition=acquisition, regions=regions, cancelled=should_stop)


def _project_timeline(root, history, objects, *, regions=None, acquisitions=None):
    available = {} if regions is None else regions
    catalogue = replay_catalogue_operations(history, base=objects_path(root).parent,
                                             regions=available, acquisitions=acquisitions)
    document = catalogue.state or object_catalogue_payload(objects)
    catalogue_objects = objects_from_payload(document, objects_path(root).parent, listing=True, regions=available)
    faces = {face.id for _, face in catalogue_objects.faces()}
    recipe = replay_recipe(history, faces)
    return _TimelineProjection(document, recipe.state)


def _commit_if_running(root, history, revised, *, acquisition=None, regions=None, cancelled=None):
    try:
        return _commit_timeline_change(root, history, revised, acquisition=acquisition,
                                       regions=regions, cancelled=cancelled)
    except InterruptedError:
        if cancelled is not None and cancelled():
            return None
        raise


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Timeline change stopped")


def _commit_timeline_change(root, history, revised, *, acquisition=None, regions=None, cancelled=None):
    _check_cancelled(cancelled)
    adjusted = active_adjustment_id(root, load_registration(root))
    objects = load_objects(root) or Objects()
    before = _project_timeline(root, history, objects)
    inputs = {} if regions is None else dict(regions)
    available = dict(inputs)
    acquisitions = None if acquisition is None else {(acquisition.solution, acquisition.result_key): acquisition}
    after = _project_timeline(root, revised, objects, regions=available, acquisitions=acquisitions)
    retained = None if acquisition is None else prepare_acquisition_write(root, acquisition, active=False)
    targets = [] if retained is None else list(retained.publication_paths())
    catalogue_changed = json_digest(before.document) != json_digest(after.document)
    path = objects_path(root)
    save_catalogue = catalogue_changed or _refresh_catalogue_receipt(path, revised)
    if save_catalogue:
        if json_digest(object_catalogue_payload(objects)) != json_digest(before.document):
            raise InvalidMeasurement("The catalogue has changes outside the saved actions. Read it again before editing.")
        regions = {**inputs, **projected_catalogue_regions(path, after.document, available)}
        targets.extend((path, previous_record_path(path), *catalogue_region_paths(root, regions)))
    location = RecipeLocation.capture(root / SURVEY_RECIPE)
    recipe_changed = before.recipe != after.recipe
    if recipe_changed:
        if not location.target.is_relative_to(root):
            raise InvalidMeasurement("The project recipe points outside the project.")
        if before.recipe:
            require_recipe_projection(location.target, before.recipe, history)
        targets.extend((location.target, previous_record_path(location.target)))
    finds = _changed_find_results(root, history, revised, acquisition)
    targets.extend(face_acquisition_path(root, adjustment) for adjustment in finds)
    selection_unchanged = derived_find_selection(history, adjusted) == derived_find_selection(revised, adjusted)
    refit = (adjusted is not None and selection_unchanged
             and (catalogue_changed or recipe_changed or adjusted in finds))
    if refit:
        targets.extend((result_path(root, adjusted), export_preferences_path(root)))
    _check_cancelled(cancelled)
    with publish_operations(root, history, revised, tuple(targets)) as provenance:
        if retained is not None:
            retained.store(root, inputs=(provenance,))
        if save_catalogue:
            store_catalogue_projection(root, after.document, expected_version=objects.saved_version,
                                       inputs=(provenance,), regions=regions)
        if recipe_changed:
            location.require_current()
            store_recipe_projection(root, location.target, after.recipe, provenance)
        for adjustment, key in finds.items():
            select_find_result(root, adjustment, key)
        if refit:
            run_survey(root, cancelled=cancelled)
        _check_cancelled(cancelled)
    objects = load_objects(root) or Objects()
    record = load_active_survey(root)
    rows = timeline_rows(revised, objects, adjusted,
                         replay_catalogue_operations(revised, base=objects_path(root).parent), record)
    skipped = sum(row.status is OperationStatus.UNAVAILABLE for row in rows)
    return TimelineChangeResult(objects, record, skipped)


def _refresh_catalogue_receipt(path, revised):
    _, receipt = read_catalogue_projection(path)
    if receipt is None:
        return False
    try:
        recorded = revised.through(receipt["operation"])
    except ValueError:
        return True
    return recorded.history_version != receipt["history_version"]


def _changed_find_results(root, before, after, acquisition):
    changes = {}
    for adjustment in sorted(find_adjustments(before) | find_adjustments(after)):
        key = timeline_find_key(after, adjustment)
        if key == timeline_find_key(before, adjustment):
            continue
        if acquisition is None or (adjustment, key) != (acquisition.solution, acquisition.result_key):
            _require_find_result(root, adjustment, key)
        changes[adjustment] = key
    return changes


def _require_find_result(root, adjustment, key):
    if key is not None and load_face_acquisition(root, adjustment, listing=True, result_key=key) is None:
        raise InvalidMeasurement("The saved Find result is unavailable. Run Find again before changing its history.")
