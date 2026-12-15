"""Project Measure's saved actions into timeline rows and historical geometry."""

from dataclasses import dataclass

from cloudet.data.face_acquisition import saved_acquired_face_count
from cloudet.data.files import project_reader
from cloudet.data.object_storage import load_objects, objects_from_payload, objects_path
from cloudet.data.object_faces import qualified_face_name
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import (
    catalogue_action_label, catalogue_seed_document, is_measure_catalogue_action, replay_catalogue_operations,
)
from cloudet.data.operations.operation_controls import deleted_actions, effective_actions
from cloudet.data.operations.operation_history import (
    Operation, OperationHistory, is_acquisition_input, is_project_input, is_register_input, read_operation_history,
)
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.pose_files import active_adjustment_id, read_project_pose_snapshot
from cloudet.data.registration_files import load_registration
from cloudet.measure.face_inputs import FitCatalogue
from cloudet.data.operations.find_history import FIND_LABEL, find_result_key, is_find_action, timeline_find_key
from cloudet.measure.measure_records import RecordedSurvey, load_active_survey, survey_record_values
from cloudet.data.survey.build_commands import read_build_command
from cloudet.data.survey.recipe_operations import (
    build_action_label, build_action_step, evaluated_build_outcomes, is_build_edit, is_recipe_input, is_recipe_load,
    replay_recipe,
    unavailable_recipe_edits,
)
from cloudet.measure.survey_calculation import SurveyPlan, calculate_survey
from cloudet.measure.survey_solution import resolve_survey_solution
from cloudet.measure.history.placements import timeline_adjustments, timeline_clouds_recorded


@dataclass(frozen=True)
class TimelineRow:
    """One visible operation, with its result or the reason it was skipped."""

    operation: Operation
    number: int
    adjustment: str | None
    label: str
    target: str
    result: str
    status: OperationStatus
    reason: str | None = None
    geometry_unavailable: bool = False


@dataclass(frozen=True)
class TimelineState:
    """The catalogue, assembled recipe and acquisition as shown on the timeline."""

    objects: Objects
    record: RecordedSurvey | None
    transforms: dict
    adjustment: str | None
    limitation: str = ""


def is_measure_action(operation):
    """List the deliberate actions made in Measure, excluding its imported state."""
    return is_find_action(operation) or is_build_edit(operation) or is_measure_catalogue_action(operation)


def measure_timeline(root, *, objects=None, adjustment=None):
    """Read the timeline and the outcomes of replaying its surviving actions."""
    with project_reader(root):
        history = read_operation_history(root) or OperationHistory()
        regions = {}
        catalogue = replay_catalogue_operations(history, base=objects_path(root).parent, regions=regions)
        if objects is None:
            objects = _catalogue_at(root, catalogue.state, history, regions)
        record = load_active_survey(root)
        active = adjustment if adjustment is not None else active_adjustment_id(root, load_registration(root))
        return history, timeline_rows(root, history, objects, active, catalogue, record)


def timeline_rows(root, history, objects, adjustment, catalogue, record):
    """Combine projected actions with the saved calculation in the active adjustment."""
    recipe = replay_recipe(history, {face.id for _, face in objects.faces()})
    outcomes = {item.identity: item for item in (*catalogue.outcomes, *recipe.outcomes)}
    deleted = deleted_actions(history)
    placements = timeline_adjustments(history, adjustment)
    unavailable = set()
    if record is not None and record.solution.identity == adjustment:
        for identity, outcome in evaluated_build_outcomes(history, record).items():
            recorded = outcomes.get(identity)
            if placements[identity] == adjustment and (recorded is None or recorded.status is OperationStatus.APPLIED):
                outcomes[identity] = outcome
                unavailable.add(identity)
    actions = [operation for operation in effective_actions(history).values()
               if is_measure_action(operation) or (is_project_input(operation) and not is_register_input(operation)
                                                    and not is_acquisition_input(operation)
                                                    and not operation.values.get("automatic_recipe"))]
    measurements = _current_measurements(record, adjustment)
    return tuple(_timeline_row(operation, number, placements[operation.identity],
                               _row_words(root, operation, objects, recipe.state,
                                          measurements if placements[operation.identity] == adjustment else {}),
                               outcomes.get(operation.identity), operation.identity in unavailable)
                 for number, operation in enumerate(actions, 1) if operation.identity not in deleted)


def _current_measurements(record, adjustment):
    if record is None or not record.is_current or record.solution.identity != adjustment:
        return {}
    return {row["id"]: f"{row['value']:.3f} {row['unit']}" for row in record.body["assembly"]["measurements"]}


def preview_measure_action(root, history_version, operation_id, *, before=False, cancelled=None):
    """Fit and assemble the requested state without replacing any saved outputs."""
    with project_reader(root):
        history = read_operation_history(root)
        if history is None or history.history_version != history_version:
            raise ValueError("The operation history changed. Select the timeline row again.")
        prefix = history.timeline_prefix(operation_id, include_selected=not before)
        regions = {}
        catalogue = replay_catalogue_operations(prefix, base=objects_path(root).parent, regions=regions)
        objects = _catalogue_at(root, catalogue.state, history, regions)
        active = active_adjustment_id(root, load_registration(root))
        identity = timeline_adjustments(history, active).get(operation_id)
        if identity is None:
            return TimelineState(objects, None, {}, None)
        solution = resolve_survey_solution(root, identity)
        if solution.suffix is None:
            raise ValueError(f"The adjustment for this operation is no longer saved ({identity}).")
        if not timeline_clouds_recorded(root, prefix, identity):
            return TimelineState(objects, None, {}, identity, "Point cloud versions were not recorded for this state.")
        poses = read_project_pose_snapshot(root, solution.suffix).pose.transforms
        if not objects.faces():
            return TimelineState(objects, None, poses, identity)
        by_face = FitCatalogue(objects, timeline_find_key(prefix, identity))
        available = {face.id for _, face in objects.faces()}
        recipe = replay_recipe(prefix, available)
        plan = SurveyPlan(solution=solution, catalogue=by_face, recipe=recipe.state if recipe.state.get("faces") else None,
                          build_notices=tuple(unavailable_recipe_edits(prefix, recipe)))
        calculation = calculate_survey(root, plan, cancelled=cancelled)
        if calculation is None:
            return None
        values = survey_record_values(calculation.measurement, calculation.comparisons, calculation.assembly)
        return TimelineState(objects, RecordedSurvey(calculation.measurement.solution, values, ()), poses, identity)


def _catalogue_at(root, document, history, regions):
    document = document or catalogue_seed_document(history)
    if document is None:
        return load_objects(root) or Objects()
    return objects_from_payload(document, objects_path(root).parent, regions=regions)


def _timeline_row(operation, number, adjustment, words, outcome, geometry_unavailable):
    label, target, result = words
    status = (OperationStatus.SUPPRESSED if operation.suppressed else
              OperationStatus.APPLIED if outcome is None else outcome.status)
    return TimelineRow(operation, number, adjustment, label, target, result, status,
                       None if outcome is None else outcome.reason, geometry_unavailable)


def _row_words(root, operation, objects, recipe, measurements):
    if is_project_input(operation):
        if is_recipe_input(operation):
            source = operation.values.get("source")
            return "Input imported", f"Build recipe · {source}" if source else "Build recipe", ""
        return "Input imported", "Objects and faces", ""
    if is_find_action(operation):
        count = len(operation.targets)
        return FIND_LABEL, f"{count} faces", _find_result_text(root, operation)
    names = _face_names(operation, objects)
    if is_build_edit(operation):
        source = operation.values.get("source")
        if is_recipe_load(operation):
            return build_action_label(operation), source or "", ""
        step = build_action_step(operation)
        result = f"{step['distance_mm']:g} mm" if "distance_mm" in step else ""
        if read_build_command(operation).section == "measures":
            result = measurements.get(step["id"], result)
        operands = _build_operand_names(operation, objects, recipe)
        targets = " · ".join(filter(None, (step.get("label", step.get("id")), *(operands or names))))
        return build_action_label(operation), targets, result
    return catalogue_action_label(operation), " · ".join(names), ""


def _find_result_text(root, operation):
    try:
        found = saved_acquired_face_count(root, operation.values["adjustment"], find_result_key(operation))
    except (OSError, ValueError, KeyError, TypeError):
        found = None
    return "" if found is None else f"{found} found"


def _current_face_titles(objects):
    return {
        face.id: qualified_face_name(None if owner is None else owner.name, face.name)
        for owner, face in objects.faces()
    }


def _build_operand_names(operation, objects, recipe):
    command = read_build_command(operation)
    operands = [operand for _, _, _, operand in command.worksheet(recipe).operands]
    face_labels = _current_face_titles(objects)
    quantity_labels = {row["id"]: row.get("label", row["id"])
                       for section in ("construct", "measures") for row in recipe.get(section) or ()}
    labels = []
    for operand in operands:
        if "face_id" in operand:
            labels.append(face_labels.get(operand["face_id"], "Missing face"))
        else:
            identity = operand["result_id"]
            labels.append(quantity_labels.get(identity, identity))
    return labels


def _face_names(operation, objects):
    faces = _current_face_titles(objects)
    names = []
    for target in (*operation.targets, *operation.creates):
        identity = target.removeprefix("face:")
        if identity in faces:
            names.append(faces[identity])
        elif identity != target:
            saved = operation.values.get("faces", {}).get("before", {}).get(identity)
            if saved is not None:
                names.append(saved["face"]["name"])
    return tuple(dict.fromkeys(names))
