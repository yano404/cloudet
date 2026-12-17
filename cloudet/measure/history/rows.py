"""Project Measure's saved actions into timeline rows and historical geometry."""

from dataclasses import dataclass

from cloudet.data.face_acquisition import read_acquisition_index
from cloudet.data.files import project_reader
from cloudet.data.object_storage import load_objects, objects_from_payload, objects_path
from cloudet.data.object_faces import qualified_face_name
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import (
    catalogue_action_label, catalogue_seed_document, is_measure_catalogue_action, replay_catalogue_operations,
)
from cloudet.data.operations.operation_history import (
    Operation, OperationHistory, is_acquisition_input, is_project_input, is_register_input, read_operation_history,
)
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.pose_files import active_adjustment_id, read_project_pose_snapshot
from cloudet.data.registration_files import load_registration
from cloudet.measure.face_inputs import FindPreview, FindPreviewUnavailable, FitCatalogue
from cloudet.data.operations.find_history import FIND_LABEL, find_action_at, is_find_action, timeline_find_key
from cloudet.measure.measure_records import RecordedSurvey, load_active_survey, survey_record_values
from cloudet.data.survey.assembly_rows import recipe_geometry_labels
from cloudet.data.survey.build_commands import BUILD_ACTION, read_build_command
from cloudet.data.survey.point_inputs import find_point_receipt
from cloudet.data.survey.recipe_operations import (
    build_action_label, build_action_step, evaluated_build_outcomes, is_build_edit, is_recipe_input, is_recipe_load,
    replay_recipe,
    unavailable_recipe_edits,
)
from cloudet.measure.survey_calculation import SurveyPlan, calculate_survey
from cloudet.measure.survey_solution import resolve_survey_solution
from cloudet.measure.history.placements import timeline_adjustments, timeline_point_inputs


@dataclass(frozen=True)
class TimelineRow:
    """One visible operation, with its entered value and replay status."""

    operation: Operation
    number: int
    adjustment: str | None
    label: str
    target: str
    value: str
    status: OperationStatus
    reason: str | None = None
    geometry_unavailable: bool = False


@dataclass(frozen=True)
class TimelineState:
    """The catalogue, assembled recipe and acquisition as shown on the timeline."""

    catalogue: FitCatalogue
    record: RecordedSurvey | None
    transforms: dict
    adjustment: str | None
    limitation: str = ""

    @property
    def objects(self):
        return self.catalogue.objects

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
        return history, timeline_rows(history, objects, active, catalogue, record)


def timeline_rows(history, objects, adjustment, catalogue, record):
    """Combine projected actions with the saved calculation in the active adjustment."""
    operand_history = _BuildOperandHistory()
    recipe = replay_recipe(history, {face.id for _, face in objects.faces()}, sources=operand_history)
    outcomes = {item.identity: item for item in (*catalogue.outcomes, *recipe.outcomes)}
    placements = timeline_adjustments(history, adjustment)
    unavailable = set()
    if record is not None and record.solution.identity == adjustment:
        for identity, outcome in evaluated_build_outcomes(history, record).items():
            recorded = outcomes.get(identity)
            if placements[identity] == adjustment and (recorded is None or recorded.status is OperationStatus.APPLIED):
                outcomes[identity] = outcome
                unavailable.add(identity)
    actions = [operation for operation in history.operations
               if is_measure_action(operation) or (is_project_input(operation) and not is_register_input(operation)
                                                    and not is_acquisition_input(operation)
                                                    and not operation.values.get("automatic_recipe"))]
    # Keep the existing names for operations that did not apply in this view.
    final_names = {row["id"]: row.get("label", row["id"]) for section in ("construct", "measures")
                   for row in recipe.state.get(section) or ()}
    return tuple(_timeline_row(operation, number, placements[operation.identity],
                               _row_words(operation, objects, recipe.state,
                                          final_names if operation.identity in unavailable
                                          else operand_history.names.get(operation.identity, final_names)),
                               outcomes.get(operation.identity), operation.identity in unavailable)
                 for number, operation in enumerate(actions, 1))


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
        catalogue_without_find = FitCatalogue(objects, None)
        if identity is None:
            return TimelineState(catalogue_without_find, None, {}, None)
        solution = resolve_survey_solution(root, identity)
        if solution.suffix is None:
            raise ValueError(f"The adjustment for this operation is no longer saved ({identity}).")
        point_inputs = timeline_point_inputs(root, prefix, identity, solution=solution)
        if point_inputs is None:
            return TimelineState(catalogue_without_find, None, {}, identity,
                                 "Point cloud versions were not recorded for this state.")
        poses = read_project_pose_snapshot(root, solution.suffix).pose.transforms
        if not objects.faces():
            point_inputs.require_current(root)
            return TimelineState(catalogue_without_find, None, poses, identity)
        available = {face.id for _, face in objects.faces()}
        recipe = replay_recipe(prefix, available)
        try:
            by_face = _preview_catalogue(root, prefix, identity, objects)
            plan = SurveyPlan(solution=solution, catalogue=by_face, recipe=recipe.state if recipe.state.get("faces") else None,
                              build_notices=tuple(unavailable_recipe_edits(prefix, recipe)), point_inputs=point_inputs)
            calculation = calculate_survey(root, plan, cancelled=cancelled)
        except FindPreviewUnavailable as error:
            point_inputs.require_current(root)
            return TimelineState(catalogue_without_find, None, {}, identity, str(error))
        if calculation is None:
            return None
        values = survey_record_values(calculation.measurement, calculation.comparisons, calculation.assembly)
        note = ("Saved Find result missing. Showing the current Find result with the same key."
                if by_face.preview_find is not None and by_face.preview_find.from_active else "")
        return TimelineState(by_face, RecordedSurvey(calculation.measurement.solution, values, ()), poses, identity, note)


def _preview_catalogue(root, history, adjustment, objects):
    key = timeline_find_key(history, adjustment)
    if key is None:
        return FitCatalogue(objects, None)
    try:
        retained = read_acquisition_index(root, adjustment, result_key=key)
        if retained is not None:
            return FitCatalogue(objects, key, FindPreview(retained))
        active = read_acquisition_index(root, adjustment)
    except (OSError, ValueError) as error:
        raise FindPreviewUnavailable(f"The saved Find result cannot be reproduced. {error}") from error
    action = find_action_at(history, adjustment)
    if active is not None and action is not None and active.acquisition.result_key == key:
        receipt = find_point_receipt(action.values)
        if (active.acquisition.scan_input_version == receipt["scan_input_version"]
                and active.entries.keys() == set(action.targets)):
            return FitCatalogue(objects, key, FindPreview(active, from_active=True))
    raise FindPreviewUnavailable("The saved Find result is unavailable for this history state.")


def _catalogue_at(root, document, history, regions):
    document = document or catalogue_seed_document(history)
    if document is None:
        return load_objects(root) or Objects()
    return objects_from_payload(document, objects_path(root).parent, regions=regions)


def _timeline_row(operation, number, adjustment, words, outcome, geometry_unavailable):
    label, target, value = words
    status = (OperationStatus.SUPPRESSED if operation.suppressed else
              OperationStatus.APPLIED if outcome is None else outcome.status)
    return TimelineRow(operation, number, adjustment, label, target, value, status,
                       None if outcome is None else outcome.reason, geometry_unavailable)


def _row_words(operation, objects, recipe, quantity_names):
    if is_project_input(operation):
        if is_recipe_input(operation):
            source = operation.values.get("source")
            return "Input imported", f"Build recipe · {source}" if source else "Build recipe", ""
        return "Input imported", "Objects and faces", ""
    if is_find_action(operation):
        count = len(operation.targets)
        return FIND_LABEL, f"{count} faces", ""
    names = _face_names(operation, objects)
    if is_build_edit(operation):
        source = operation.values.get("source")
        if is_recipe_load(operation):
            return build_action_label(operation), source or "", ""
        step = build_action_step(operation)
        command = read_build_command(operation)
        worksheet = command.worksheet(recipe)
        operands = _build_operand_names(worksheet, objects, quantity_names)
        result_name = None if command.kind == "geometry.delete" else step.get("label", step.get("id"))
        targets = " · ".join(filter(None, (result_name, *(operands or names))))
        return build_action_label(operation), targets, _entered_build_values(command, worksheet)
    return catalogue_action_label(operation), " · ".join(names), ""


def _entered_build_values(command, worksheet):
    if command.section == "measures":
        return ""
    if command.section == "centre_sizes":
        return " · ".join(f"{pair['axis'].upper()} {pair['nominal_offset_mm']:g} mm"
                          for pair in command.arguments["pairs"] if pair["nominal_offset_mm"] is not None)
    parameters = command.arguments.get("parameters", {})
    return " · ".join(f"{parameters[field.step_key]:g}{field.suffix}"
                      for field in worksheet.scalars if field.step_key in parameters)


def _current_face_titles(objects):
    return {
        face.id: qualified_face_name(None if owner is None else owner.name, face.name)
        for owner, face in objects.faces()
    }


class _BuildOperandHistory:
    """Remember the displayed result names each confirmed Build action used."""

    def __init__(self):
        self.names = {}

    def note_produced_rows(self, previous, _updated, operation):
        """Capture only the result references from just before a successful edit."""
        if operation.kind != BUILD_ACTION:
            return
        worksheet = read_build_command(operation).worksheet(previous)
        references = [operand["result_id"] for _, _, _, operand in worksheet.operands if "result_id" in operand]
        if references:
            labels = recipe_geometry_labels(previous)
            self.names[operation.identity] = {identity: labels.get(identity, identity) for identity in references}


def _build_operand_names(worksheet, objects, quantity_names):
    operands = [operand for _, _, _, operand in worksheet.operands]
    face_labels = _current_face_titles(objects)
    labels = []
    for operand in operands:
        if "face_id" in operand:
            labels.append(face_labels.get(operand["face_id"], "Missing face"))
        else:
            identity = operand["result_id"]
            labels.append(quantity_names.get(identity, identity))
    return labels


def _face_names(operation, objects):
    faces = _current_face_titles(objects)
    names = []
    for target in (*operation.targets, *operation.creates):
        identity = target.removeprefix("face:")
        if identity in faces:
            names.append(faces[identity])
    return tuple(dict.fromkeys(names))
