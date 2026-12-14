"""Calculate and publish a complete survey result for a project."""

from dataclasses import dataclass, replace
from copy import deepcopy
from pathlib import Path

from cloudet.data.survey.paths import result_path, SURVEY_RECIPE
from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.data.files import capture_reads, project_writer, read_bytes
from cloudet.data.object_storage import load_objects
from cloudet.data.operations.operation_history import OperationHistory, read_operation_history
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.operations.operation_updates import publish_operations, record_operation_undo
from cloudet.data.operations.project_seed import starting_operations
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.records import previous_record_path
from cloudet.data.registration_files import load_registration
from cloudet.measure.editable_recipe import recipe_from_result
from cloudet.measure.recipe_files import load_recipe, require_recipe_projection, scoped_face_recipe, store_recipe_projection
from cloudet.measure.measure_records import has_recorded_survey, load_active_survey, read_recorded_survey, save_measure_results
from cloudet.measure.find_faces import find_faces
from cloudet.measure.find_recording import restore_edited_find
from cloudet.measure.measure_survey import SurveyMeasurement, measure_survey
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.recipe_checks import CheckedRecipe, check_recipe
from cloudet.measure.recipe_operations import is_build_edit, prepare_recipe_edit, replay_recipe, unavailable_recipe_edits
from cloudet.measure.source_comparison import compare_survey
from cloudet.measure.survey_assembly import SurveyAssembly, build_survey
from cloudet.measure.survey_reads import RecipeLocation, SurveyReadSet
from cloudet.measure.survey_solution import resolve_survey_solution



@dataclass(frozen=True)
class SurveyRun:
    """The measured geometry, source diagnostics and the path to their record."""

    measurement: SurveyMeasurement
    comparisons: list
    assembly: SurveyAssembly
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
        with capture_reads(isolated=True):
            history = read_operation_history(root)
        if history is not None:
            replayed = replay_recipe(history, _catalogue_face_ids(root))
            if replayed.outcomes:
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
            measured = measure_survey(root, solution=selection, cancelled=cancelled, progress=progress)
            if measured is None or (cancelled is not None and cancelled()):
                return None
            comparisons = compare_survey(measured)
            if required_face is not None and not any(face.face_id == required_face for face, _ in comparisons):
                raise InvalidMeasurement(f"no face {required_face!r}")
            assembly = build_survey(measured, recipe)
            if build_notices:
                assembly = replace(assembly, warnings=(*assembly.warnings, *build_notices))
            reads = SurveyReadSet(root, records, location, measured.reads.cloud_files)
            if cancelled is not None and cancelled():
                return None
            saved = save_measure_results(root, measured, comparisons, assembly, reads)
    return SurveyRun(measured, comparisons, assembly, saved, reads)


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
        return _refit(project, record)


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
    """Build with the proposed recipe and commit the two records together."""
    root = Path(project).resolve(strict=True)
    recipe = deepcopy(recipe)
    checked = check_recipe(recipe)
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
            previous, recipe, base, _catalogue_face_ids(root), source_name=None if selected is None else selected.name,
            loaded_from=loaded_from,
        )
        return _publish_recipe(root, _RecipePublication(recipe, checked), history, (*starting, *actions))


def undo_build_action(project, identity):
    """Rebuild from the saved recipe with one action removed from replay."""
    root = Path(project).resolve(strict=True)
    with project_writer(root):
        history = read_operation_history(root) or OperationHistory()
        operation = record_operation_undo(history, identity, is_build_edit)
        available_faces = _catalogue_face_ids(root)
        before = replay_recipe(history, available_faces)
        if not any(result.identity == identity and result.status is OperationStatus.APPLIED for result in before.outcomes):
            raise InvalidMeasurement("The Build action is not applied.")
        revised = OperationHistory((*history.operations, operation))
        after = replay_recipe(revised, available_faces)
        notices = tuple(unavailable_recipe_edits(revised, after))
        _publish_recipe(root, _RecipePublication(after.state, expected=before.state, notices=notices), history, (operation,))
        return load_active_survey(root)


def _publish_recipe(root, publication, history, operations):
    location = RecipeLocation.capture(root / SURVEY_RECIPE)
    destination = location.target
    if not destination.is_relative_to(root):
        raise InvalidMeasurement("The project recipe points outside the project.")
    if publication.expected is not None:
        require_recipe_projection(destination, publication.expected, history)
    recipe = publication.recipe
    with capture_reads(include_missing=True) as records:
        measured = measure_survey(root)
        assembly = build_survey(measured, recipe if recipe.get("faces") else None)
        comparisons = compare_survey(measured)
    if publication.checked is not None:
        _require_built_quantities(publication.checked, assembly)
    if publication.notices:
        assembly = replace(assembly, warnings=(*assembly.warnings, *publication.notices))
    result = result_path(root, measured.solution.identity)
    location.require_current()
    targets = (destination, previous_record_path(destination), result)
    with publish_operations(root, history, operations, targets) as provenance:
        store_recipe_projection(root, destination, recipe, provenance)
        reads = SurveyReadSet(root, {**records, destination: read_bytes(destination)}, location, measured.reads.cloud_files)
        save_measure_results(root, measured, comparisons, assembly, reads)
    return destination


def _require_built_quantities(checked, assembly):
    expected = {step.recorded["id"] for step in checked.constructions}
    expected.update(step["id"] for step in checked.measurements)
    actual = set(assembly.planes) | set(assembly.lines) | set(assembly.points)
    actual.update(row["id"] for row in assembly.measurements)
    missing = sorted(expected - actual)
    if checked.frame is not None and assembly.frame is None:
        missing.append("the selected coordinate frame")
    if missing:
        detail = "; ".join(assembly.warnings)
        raise InvalidMeasurement(f"Could not build {', '.join(missing)}." + (f" {detail}" if detail else ""))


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
