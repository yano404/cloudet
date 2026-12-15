"""Calculate and publish a complete survey result for a project."""

from dataclasses import dataclass, replace
from copy import deepcopy
from pathlib import Path

from cloudet.data.survey.paths import result_path, SURVEY_RECIPE
from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.data.files import capture_reads, project_writer, read_bytes
from cloudet.data.object_storage import load_objects
from cloudet.data.operations.find_history import FIND_SELECTION_CHANGED
from cloudet.data.operations.operation_controls import effective_actions
from cloudet.data.operations.operation_history import OperationHistory, read_operation_history
from cloudet.data.operations.operation_updates import publish_operations, undo_operation
from cloudet.data.operations.project_seed import starting_operations
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.records import previous_record_path
from cloudet.data.registration_files import load_registration
from cloudet.data.survey.editable_recipe import operation_identity, recipe_from_result
from cloudet.measure.recipe_files import (
    load_recipe, replay_project_recipe, require_recipe_projection, scoped_face_recipe, store_recipe_projection,
)
from cloudet.measure.export_selection import carry_export_marks
from cloudet.measure.measure_records import (
    RecordedSurvey, has_recorded_survey, load_active_survey, read_recorded_survey, save_measure_results,
    survey_record_values,
)
from cloudet.measure.find_faces import find_faces
from cloudet.measure.find_recording import restore_edited_find
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.recipe_checks import CheckedRecipe, check_recipe
from cloudet.data.survey.build_commands import BUILD_ACTION, read_build_command, record_build_command
from cloudet.data.survey.recipe_operations import (
    is_build_edit, is_recipe_load, prepare_recipe_edit, recipe_load_action, replay_recipe, unavailable_recipe_edits,
)
from cloudet.measure.survey_calculation import SurveyCalculation, SurveyPlan, calculate_survey
from cloudet.measure.survey_reads import RecipeLocation, SurveyReadSet
from cloudet.measure.survey_solution import resolve_survey_solution



@dataclass(frozen=True)
class SurveyRun(SurveyCalculation):
    """A calculated survey and the records published with it."""
    saved: Path
    reads: SurveyReadSet


@dataclass(frozen=True)
class _RecipePublication:
    recipe: dict
    checked: CheckedRecipe | None = None
    expected: dict | None = None
    notices: tuple = ()


def _assembly_recipe(root, location, *, project_recipe):
    try:
        projected = load_recipe(location.target)
    except FileNotFoundError as error:
        if project_recipe and error.filename == str(location.target):
            projected = None
        else:
            raise
    if project_recipe:
        history, replayed = replay_project_recipe(root)
        if replayed is not None and replayed.outcomes:
            recipe = replayed.state if replayed.state.get("faces") else None
            return recipe, tuple(unavailable_recipe_edits(history, replayed))
    return projected, ()


def _catalogue_face_ids(root):
    objects = load_objects(root)
    return set() if objects is None else {face.id for _, face in objects.faces()}


def run_survey(project, *, solution=ACTIVE_SOLUTION, recipe_path=None, required_face=None,
               cancelled=None, progress=None) -> SurveyRun | None:
    """Measure one adjustment and publish the result under the caller's editing rights."""
    root = Path(project).resolve(strict=True)
    if not root.is_dir():
        raise InvalidMeasurement(f"project directory does not exist: {root}")
    with project_writer(root):
        selection = resolve_survey_solution(root, solution) if solution else ACTIVE_SOLUTION
        with capture_reads(include_missing=True) as records:
            if cancelled is not None and cancelled():
                return None
            selected = root / SURVEY_RECIPE if recipe_path is None else Path(recipe_path)
            location = RecipeLocation.capture(selected)
            recipe, build_notices = _assembly_recipe(root, location, project_recipe=recipe_path is None)
            if recipe is not None and any(not isinstance(spec, dict) or "face_id" not in spec
                                          for spec in recipe.get("faces", {}).values()):
                objects = load_objects(root)
                if objects is None:
                    raise InvalidMeasurement("Create objects and faces before loading this recipe.")
                recipe = scoped_face_recipe(recipe, objects)
            plan = SurveyPlan(solution=selection, recipe=recipe, required_face=required_face, build_notices=build_notices)
            calculation = calculate_survey(root, plan, cancelled=cancelled, progress=progress)
            if calculation is None or (cancelled is not None and cancelled()):
                return None
            return _save_calculation(root, calculation, records, location)


def _save_calculation(root, calculation, records, location, *, loaded=False, renamed=None):
    measured, assembly = calculation.measurement, calculation.assembly
    reads = SurveyReadSet(root, records, location, measured.reads.cloud_files)
    previous = None
    if has_recorded_survey(root, measured.solution.identity):
        with capture_reads(isolated=True):
            previous = read_recorded_survey(root, measured.solution.identity)
    source = _stored_recipe(root, previous) if previous is not None else None
    loaded = loaded or (location.selected != root / SURVEY_RECIPE and source != location.selected)
    body = survey_record_values(measured, calculation.comparisons, assembly)
    if "export" not in assembly.recipe or (previous is not None and not loaded):
        result = RecordedSurvey(measured.solution, body, ())
        marks = carry_export_marks(previous, result, renamed=renamed)
        recipe = {**assembly.recipe, "export": marks}
        assembly = replace(assembly, recipe=recipe)
        body["assembly"]["recipe"] = recipe
    path = save_measure_results(root, measured.solution, body, reads)
    return SurveyRun(measured, calculation.comparisons, assembly, path, reads)


def refit_after_edit(project):
    """Replace the active survey with a fit using the updated inputs."""
    with project_writer(project):
        return _refit(project, load_active_survey(project))


def refit_stale(project, solution):
    """Refit an out-of-date survey if it still belongs to the same solution."""
    with project_writer(project):
        record = load_active_survey(project)
        if record is None or record.is_current or record.solution.identity != solution:
            return record
        if FIND_SELECTION_CHANGED not in record.outdated_inputs:
            return _refit(project, record)
    return refit_after_switch(project, solution)


def refit_after_switch(project, solution, previous=None, *, cancelled=lambda: False, progress=lambda *_: None):
    """Adopt a current result or acquire and rebuild for the newly active adjustment."""
    with project_writer(project):
        _require_active_adjustment(project, solution)
        restore_edited_find(project, solution)
        record = load_active_survey(project)
    previous_record = None
    if previous is not None and has_recorded_survey(project, previous):
        previous_record = read_recorded_survey(project, previous)
    recipe_path = _stored_recipe(project, previous_record or record) if previous_record or record else None
    if record is not None and record.is_current and _stored_recipe(project, record) == recipe_path:
        return record
    objects = load_objects(project)
    if objects is not None and any(face.photo for _, face in objects.faces()):
        find_faces(project, cancelled=cancelled, progress=progress, solution=solution, reuse=True)
    if cancelled():
        return None
    with project_writer(project):
        _require_active_adjustment(project, solution)
        if run_survey(project, recipe_path=recipe_path, cancelled=cancelled) is None:
            return None
        return load_active_survey(project)


def _require_active_adjustment(project, solution):
    if active_adjustment_id(project, load_registration(project)) != solution:
        raise InvalidMeasurement("The active adjustment changed before Measure could start.")


def _refit(project, record):
    recipe_path = _stored_recipe(project, record) if record is not None else None
    run_survey(project, recipe_path=recipe_path)
    return load_active_survey(project)


def save_survey_recipe(project, previous, recipe, *, loaded_from=None):
    """Replace the recipe with the complete values supplied by an import."""
    check_recipe(deepcopy(recipe))
    return _save_build_action(project, previous, recipe_load_action(previous, recipe, loaded_from))


def save_survey_build(project, previous, command):
    """Apply a confirmed Build command to the recipe read by the operator."""
    action = record_build_command(command, adjustment=previous.solution.identity, inputs=previous.inputs)
    return _save_build_action(project, previous, action)


def _save_build_action(project, previous, action):
    root = Path(project).resolve(strict=True)
    with project_writer(root):
        active = load_active_survey(root)
        if active is None or not active.is_current or active != previous:
            raise InvalidMeasurement("The measured inputs changed. Open Build again before saving the recipe.")
        history = read_operation_history(root)
        selected = _stored_recipe(root, active)
        measured_recipe = None if selected is None else recipe_from_result(active)
        starting = starting_operations(root, history, measured_recipe=measured_recipe)
        base = history if not starting else OperationHistory(starting)
        recipe, actions = prepare_recipe_edit(
            previous, action, base, _catalogue_face_ids(root), source_name=None if selected is None else selected.name,
        )
        checked = check_recipe(deepcopy(recipe)) if recipe.get("faces") else None
        return _publish_recipe(root, _RecipePublication(recipe, checked), history, (*starting, *actions),
                               loaded=is_recipe_load(action), renamed=_renamed_result(action, recipe_from_result(active)))


def _renamed_result(action, original_recipe, *, reverse=False):
    if action.kind != BUILD_ACTION:
        return None
    command = read_build_command(action)
    if command.kind != "geometry.rename":
        return None
    measures = original_recipe.get("measures") or ()
    is_measurement = any(step["id"] == command.target for step in measures)
    renamed = operation_identity(command.arguments["name"], measurement=is_measurement)
    return (renamed, command.target) if reverse else (command.target, renamed)


def undo_build_action(project, identity):
    """Rebuild from the saved recipe with one action removed from replay."""
    root = Path(project).resolve(strict=True)
    with undo_operation(root, identity, is_build_edit) as undo:
        available_faces = _catalogue_face_ids(root)
        before = replay_recipe(undo.history, available_faces)
        undo.require_applied(before.outcomes, "The Build action is not applied.")
        revised = undo.revised
        after = replay_recipe(revised, available_faces)
        notices = tuple(unavailable_recipe_edits(revised, after))
        action = effective_actions(undo.history)[identity]
        renamed = _renamed_result(action, after.state, reverse=True)
        _publish_recipe(root, _RecipePublication(after.state, expected=before.state, notices=notices),
                        undo.history, (undo.reversal,), renamed=renamed)
        return load_active_survey(root)


def _publish_recipe(root, publication, history, operations, *, loaded=False, renamed=None):
    location = RecipeLocation.capture(root / SURVEY_RECIPE)
    destination = location.target
    if not destination.is_relative_to(root):
        raise InvalidMeasurement("The project recipe points outside the project.")
    if publication.expected is not None:
        require_recipe_projection(destination, publication.expected, history)
    recipe = publication.recipe
    plan = SurveyPlan(recipe=recipe if recipe.get("faces") else None,
                      build_notices=publication.notices, checked_recipe=publication.checked)
    with capture_reads(include_missing=True) as records:
        calculation = calculate_survey(root, plan)
    result = result_path(root, calculation.measurement.solution.identity)
    location.require_current()
    targets = (destination, previous_record_path(destination), result)
    with publish_operations(root, history, operations, targets) as provenance:
        store_recipe_projection(root, destination, recipe, provenance)
        _save_calculation(root, calculation, {**records, destination: read_bytes(destination)}, location,
                          loaded=loaded, renamed=renamed)
    return destination


def _stored_recipe(project, record):
    for item in record.inputs:
        if "recipe_selection" in item:
            path = Path(item["recipe_selection"])
            if path.is_absolute():
                raise InvalidMeasurement("The saved recipe selection is not project-relative.")
            if path == SURVEY_RECIPE:
                return None
            return Path(project) / path
    return None
