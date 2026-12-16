"""Calculate and publish a complete survey result for a project."""

from dataclasses import dataclass, replace
from copy import deepcopy
from os.path import relpath
from pathlib import Path

from cloudet.data.survey.paths import result_path, SURVEY_RECIPE
from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.data.files import capture_reads, project_reader, project_writer, read_bytes
from cloudet.data.object_storage import load_objects
from cloudet.data.operations.find_history import FIND_SELECTION_CHANGED
from cloudet.data.operations.operation_history import OperationHistory, OperationHistoryChanged, read_operation_history
from cloudet.data.operations.operation_updates import publish_operations
from cloudet.data.operations.project_seed import starting_operations
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.records import InvalidRecord, previous_record_path
from cloudet.data.registration_files import load_registration
from cloudet.data.survey.editable_recipe import discard_recipe_faces, recipe_from_result
from cloudet.data.survey.export_preferences import (
    ExportPreferences, export_preferences_path, read_export_preferences, revised_export_preferences,
)
from cloudet.data.survey.recipe_faces import recipe_geometry, unverified_saved_face_names
from cloudet.measure.recipe_files import (
    load_recipe, replay_project_recipe, scoped_face_recipe, store_recipe_projection,
)
from cloudet.measure.measure_records import (
    RecordedSurvey, active_find_refit_block, has_recorded_survey, load_active_survey, read_active_survey,
    read_recorded_survey, save_measure_results, survey_record_values,
)
from cloudet.measure.find_faces import find_faces
from cloudet.measure.find_recording import restore_edited_find
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.recipe_checks import check_recipe
from cloudet.data.survey.build_commands import record_build_command
from cloudet.data.survey.recipe_operations import (
    prepare_recipe_edit, recipe_load_action, replayed_recipe_sources, unavailable_recipe_edits,
)
from cloudet.measure.survey_calculation import SurveyCalculation, SurveyPlan, calculate_survey
from cloudet.measure.survey_reads import RecipeLocation, SurveyReadSet
from cloudet.measure.survey_solution import resolve_survey_solution



@dataclass(frozen=True)
class SurveyRun(SurveyCalculation):
    """A calculated survey and the records published with it."""
    saved: Path
    reads: SurveyReadSet


def _assembly_recipe(root, location, *, project_recipe):
    try:
        projected = load_recipe(location.target)
    except FileNotFoundError as error:
        if project_recipe and error.filename == str(location.target):
            projected = None
        else:
            raise
    history = None
    if project_recipe:
        history, replayed = replay_project_recipe(root)
        if replayed is not None and replayed.outcomes:
            recipe = replayed.state if replayed.state.get("faces") else None
            return recipe, tuple(unavailable_recipe_edits(history, replayed))
    if projected is None:
        return projected, ()
    if all(isinstance(spec, dict) and "face_id" in spec for spec in projected.get("faces", {}).values()):
        return projected, ()
    objects = load_objects(root)
    if objects is None:
        raise InvalidMeasurement("Create objects and faces before loading this recipe.")
    initial_recipe = project_recipe and (history is None or not history.operations)
    if initial_recipe:
        problems = unverified_saved_face_names(projected, objects.edits)
        if problems:
            discard_recipe_faces(projected, problems)
            notices = tuple(f"Saved recipe: {reason}" for reason in problems.values())
            return (projected if projected["faces"] else None), notices
    return scoped_face_recipe(projected, objects), ()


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
            plan = SurveyPlan(solution=selection, recipe=recipe, required_face=required_face, build_notices=build_notices)
            calculation = calculate_survey(root, plan, cancelled=cancelled, progress=progress)
            if calculation is None or (cancelled is not None and cancelled()):
                return None
        previous = _previous_result(root, calculation.measurement.solution.identity)
        return _save_calculation(root, calculation, records, location, previous=previous)


def _previous_result(root, identity):
    if not has_recorded_survey(root, identity):
        return None
    with capture_reads(isolated=True):
        return read_recorded_survey(root, identity)


def _save_calculation(root, calculation, records, location, *, previous):
    measured, assembly = calculation.measurement, calculation.assembly
    reads = SurveyReadSet(root, records, location, measured.reads.cloud_files)
    sources = {}
    if location.selected == root / SURVEY_RECIPE:
        with capture_reads(isolated=True):
            history = read_operation_history(root)
            sources = replayed_recipe_sources(history, _catalogue_face_ids(root), assembly.recipe)
    initial_preferences = None
    if "export" in assembly.recipe:
        marked = assembly.recipe["export"]
        if marked is not None and previous is None and read_export_preferences(root, measured.solution.identity) is None:
            body = survey_record_values(measured, calculation.comparisons, assembly)
            selection = Path(relpath(location.selected, root)).as_posix()
            supplied = RecordedSurvey(measured.solution, body, ({"recipe_selection": selection},), row_sources=sources)
            initial_preferences = revised_export_preferences(supplied, marked, ExportPreferences())
        assembly = replace(assembly, recipe=recipe_geometry(assembly.recipe))
    body = survey_record_values(measured, calculation.comparisons, assembly)
    path = save_measure_results(root, measured.solution, body, reads, sources=sources,
                                initial_preferences=initial_preferences)
    return SurveyRun(measured, calculation.comparisons, assembly, path, reads)


def refit_after_edit(project):
    """Replace the active survey with a fit using the updated inputs."""
    with project_writer(project):
        return _refit(project, load_active_survey(project)).record


def refit_stale_survey(project, solution):
    """Refit a stale result while retaining a reason automatic work was blocked."""
    with project_writer(project):
        state = read_active_survey(project)
        record = state.record
        if state.refit_block or record is None or record.is_current or record.solution.identity != solution:
            return state
        if FIND_SELECTION_CHANGED not in record.outdated_inputs:
            return _refit(project, record)
    return refit_switched_survey(project, solution)


def refit_switched_survey(project, solution, previous=None, *, cancelled=lambda: False, progress=lambda *_: None):
    """Prepare the switched survey and return any automatic refit refusal to the window."""
    with project_writer(project):
        _require_active_adjustment(project, solution)
        state = read_active_survey(project)
        if state.refit_block:
            return state
        if restore_edited_find(project, solution):
            state = read_active_survey(project)
            if state.refit_block:
                return state
    record = state.record
    previous_record = None
    if previous is not None and has_recorded_survey(project, previous):
        previous_record = read_recorded_survey(project, previous)
    recipe_path = _stored_recipe(project, previous_record or record) if previous_record or record else None
    if record is not None and record.is_current and _stored_recipe(project, record) == recipe_path:
        return state
    objects = load_objects(project)
    if objects is not None and any(face.photo for _, face in objects.faces()):
        try:
            find_faces(project, cancelled=cancelled, progress=progress, solution=solution, reuse=True)
        except (OSError, InvalidRecord, InvalidMeasurement, OperationHistoryChanged):
            with project_reader(project):
                if active_adjustment_id(project, load_registration(project)) == solution:
                    if block := active_find_refit_block(project, solution):
                        return replace(read_active_survey(project), refit_block=block)
            raise
    if cancelled():
        return None
    with project_writer(project):
        _require_active_adjustment(project, solution)
        state = read_active_survey(project)
        if state.refit_block:
            return state
        if run_survey(project, recipe_path=recipe_path, cancelled=cancelled) is None:
            return None
        return read_active_survey(project)


def _require_active_adjustment(project, solution):
    if active_adjustment_id(project, load_registration(project)) != solution:
        raise InvalidMeasurement("The active adjustment changed before Measure could start.")


def _refit(project, record):
    recipe_path = _stored_recipe(project, record) if record is not None else None
    run_survey(project, recipe_path=recipe_path)
    return read_active_survey(project)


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
        return _publish_recipe(root, recipe, history, (*starting, *actions), checked=checked)


def _publish_recipe(root, recipe, history, operations, *, checked):
    location = RecipeLocation.capture(root / SURVEY_RECIPE)
    destination = location.target
    if not destination.is_relative_to(root):
        raise InvalidMeasurement("The project recipe points outside the project.")
    recipe = recipe_geometry(recipe)
    plan = SurveyPlan(recipe=recipe if recipe.get("faces") else None, checked_recipe=checked)
    with capture_reads(include_missing=True) as records:
        calculation = calculate_survey(root, plan)
    identity = calculation.measurement.solution.identity
    result = result_path(root, identity)
    previous = _previous_result(root, identity)
    location.require_current()
    targets = (destination, previous_record_path(destination), result, export_preferences_path(root))
    with publish_operations(root, history, (history or OperationHistory()).appending(operations), targets) as provenance:
        store_recipe_projection(root, destination, recipe, provenance)
        _save_calculation(root, calculation, {**records, destination: read_bytes(destination)}, location,
                          previous=previous)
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
