"""Project Measure's saved actions into timeline rows and historical geometry."""

from dataclasses import dataclass

from cloudet.data.files import project_reader
from cloudet.data.object_storage import load_objects, objects_from_payload, objects_path
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import catalogue_seed_document, replay_catalogue_operations
from cloudet.data.operations.operation_controls import deleted_actions, effective_actions
from cloudet.data.operations.operation_history import PROJECT_SEED, Operation, OperationHistory, read_operation_history
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.pose_files import active_adjustment_id, read_project_pose_snapshot
from cloudet.data.registration_files import load_registration
from cloudet.measure.face_inputs import FitCatalogue
from cloudet.measure.find_recording import find_result_key
from cloudet.measure.measure_records import RecordedSurvey, load_active_survey, survey_record_values
from cloudet.measure.measure_survey import measure_survey
from cloudet.measure.recipe_operations import evaluated_build_outcomes, is_build_edit, replay_recipe, unavailable_recipe_edits
from cloudet.measure.source_comparison import compare_survey
from cloudet.measure.survey_assembly import build_survey
from cloudet.measure.survey_solution import resolve_survey_solution
from cloudet.measure.timeline_placements import timeline_adjustments, timeline_clouds_recorded


_FIND_ACTION = "measure.find"
_FACE_ACTIONS = {
    "pick": "Pick points", "replace_pick": "Replace picked points", "approval": "Looks right",
    "fit_scope": "Fit in region", "scan_exclusion": "Exclude scan", "mark_exclusion": "Exclude Mark plane",
    "region_exclusion": "Exclude region", "split": "Split face", "move_measured_points": "Move points to",
    "move_scan_sources": "Move scan sources",
}
_GEOMETRY_FIELDS = ("construct", "measures")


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
    return (operation.kind == _FIND_ACTION or is_build_edit(operation)
            or operation.values.get("workspace") == "measure"
            or operation.kind.removeprefix("catalogue.") in _FACE_ACTIONS)


def is_find_action(operation):
    """Recognize an explicit acquisition that can be replayed from its saved result."""
    return operation.kind == _FIND_ACTION


def measure_timeline(root, *, objects=None, adjustment=None, record=None):
    """Read the timeline and the outcomes of replaying its surviving actions."""
    with project_reader(root):
        history = read_operation_history(root) or OperationHistory()
        catalogue = replay_catalogue_operations(history)
        if objects is None:
            objects = _catalogue_at(root, catalogue.state, history)
        if record is None:
            record = load_active_survey(root)
        active = adjustment if adjustment is not None else active_adjustment_id(root, load_registration(root))
        return history, timeline_rows(history, objects, active, catalogue, record)


def timeline_rows(history, objects, adjustment, catalogue, record):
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
    actions = [operation for operation in effective_actions(history).values() if is_measure_action(operation)]
    return tuple(_timeline_row(operation, number, placements[operation.identity], objects,
                               outcomes.get(operation.identity), operation.identity in unavailable)
                 for number, operation in enumerate(actions, 1) if operation.identity not in deleted)


def preview_measure_action(root, history_version, operation_id, *, cancelled=None):
    """Fit and assemble the requested state without replacing any saved outputs."""
    with project_reader(root):
        history = read_operation_history(root)
        if history is None or history.history_version != history_version:
            raise ValueError("The operation history changed. Select the timeline row again.")
        prefix = history.timeline_prefix(operation_id)
        catalogue = replay_catalogue_operations(prefix)
        objects = _catalogue_at(root, catalogue.state, history)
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
        measured = measure_survey(root, solution=solution, catalogue=by_face, cancelled=cancelled)
        if measured is None:
            return None
        available = {face.id for _, face in objects.faces()}
        recipe = replay_recipe(prefix, available)
        assembly = build_survey(measured, recipe.state if recipe.state.get("faces") else None)
        values = survey_record_values(measured, compare_survey(measured), assembly)
        notices = list(unavailable_recipe_edits(prefix, recipe))
        values["assembly"]["warnings"] = [*values["assembly"]["warnings"], *notices]
        return TimelineState(objects, RecordedSurvey(measured.solution, values, ()), poses, identity)


def _catalogue_at(root, document, history):
    document = document or catalogue_seed_document(history)
    if document is None:
        return load_objects(root) or Objects()
    return objects_from_payload(document, objects_path(root).parent)


def timeline_find_key(history, adjustment):
    """Identify the last applicable explicit Find in the chosen adjustment."""
    finds = [operation for operation in effective_actions(history).values() if not operation.suppressed
             and operation.kind == _FIND_ACTION and operation.values.get("adjustment") == adjustment]
    if finds:
        return find_result_key(finds[-1])
    original = next((operation for operation in history.operations if is_find_action(operation)
                     and operation.values.get("adjustment") == adjustment), None)
    if original is not None and "outcome" in original.values:
        return original.values["outcome"].get("previous_result_key")
    seed = next((operation for operation in history.operations if operation.kind == PROJECT_SEED), None)
    return None if seed is None else seed.values["acquisitions"].get(adjustment)


def _timeline_row(operation, number, adjustment, objects, outcome, geometry_unavailable):
    label, target, result = _row_words(operation, objects)
    status = (OperationStatus.SUPPRESSED if operation.suppressed else
              OperationStatus.APPLIED if outcome is None else outcome.status)
    return TimelineRow(operation, number, adjustment, label, target, result, status,
                       None if outcome is None else outcome.reason, geometry_unavailable)


def _row_words(operation, objects):
    if operation.kind == _FIND_ACTION:
        count = len(operation.targets)
        found = operation.values.get("outcome", {}).get("found")
        return "Find faces from photogrammetry", f"{count} faces", "" if found is None else f"{found} found"
    names = _face_names(operation, objects)
    if is_build_edit(operation):
        values = operation.values["sections"]
        entries = [row for section in _GEOMETRY_FIELDS for change in ("add", "edit")
                   for row in values.get(section, {}).get(change, {}).values()]
        step = entries[0] if entries else {}
        label = str(step.get("op", "Build edit")).replace("_", " ").capitalize()
        result = f"{step['distance_mm']:g} mm" if "distance_mm" in step else ""
        targets = " · ".join(filter(None, (step.get("id"), " · ".join(names))))
        return label, targets, result
    name = operation.kind.removeprefix("catalogue.")
    label = _FACE_ACTIONS.get(name) or name.replace("_", " ").capitalize()
    return label, " · ".join(names), ""


def _face_names(operation, objects):
    faces = {face.id: f"{owner.name} › {face.name}" if owner is not None else face.name for owner, face in objects.faces()}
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
