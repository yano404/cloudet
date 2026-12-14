"""Resolve a timeline action's replacement operands at its place in history."""

from dataclasses import dataclass

from cloudet.data.files import project_reader
from cloudet.data.object_storage import load_objects, object_catalogue_payload, objects_from_payload, objects_path
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import catalogue_seed_document, is_catalogue_edit, replay_catalogue_operations
from cloudet.data.operations.operation_controls import deleted_actions, effective_actions
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.recipe_operations import is_build_edit
from cloudet.measure.timeline import is_find_action, is_measure_action, preview_measure_action
from cloudet.measure.find_faces import revise_find
from cloudet.measure.find_recording import find_result_key
from cloudet.measure.timeline_operands import TargetChoice, TimelineOperand
from cloudet.measure.timeline_build_edit import build_operand_edit, build_operands
from cloudet.measure.timeline_catalogue_edit import catalogue_operand_edit, catalogue_operands
from cloudet.measure.timeline_inspection_edit import inspection_replacement


@dataclass(frozen=True)
class _EditContext:
    root: object
    history: object
    action: object
    prefix: object
    document: dict
    base: object

    def objects(self):
        return objects_from_payload(self.document, self.base, listing=True)

    def build_geometry(self):
        state = preview_measure_action(self.root, self.history.history_version, self.action.identity)
        return None if state.record is None else state.record.body


def has_replaceable_targets(operation):
    """Recognize Measure's saved actions that have an Edit command."""
    return is_measure_action(operation) and (
        is_build_edit(operation) or is_catalogue_edit(operation) or is_find_action(operation)
    )


def require_timeline_action(root, version, identity):
    """Read the selected action only if it is still at the version the user saw."""
    history = read_operation_history(root)
    if history is None or history.history_version != version:
        raise InvalidMeasurement("The operation history changed. Select the timeline row again.")
    action = effective_actions(history).get(identity)
    if action is None or not is_measure_action(action) or identity in deleted_actions(history):
        raise InvalidMeasurement("The Measure action is no longer on the timeline.")
    return history, action


def _before_action(history, identity):
    earlier = {operation.identity for operation in history.through(identity).operations[:-1]}
    return history.for_replay(lambda operation: operation.identity in earlier)


def _edit_context(root, history, action):
    prefix = _before_action(history, action.identity)
    document = replay_catalogue_operations(prefix).state or catalogue_seed_document(history)
    if document is None:
        document = object_catalogue_payload(load_objects(root) or Objects())
    return _EditContext(root, history, action, prefix, document, objects_path(root).parent)


def timeline_replacements(root, version, identity):
    """Offer compatible destinations available before the selected operation."""
    with project_reader(root):
        history, action = require_timeline_action(root, version, identity)
        context = _edit_context(root, history, action)
        if is_build_edit(action):
            return build_operands(context.prefix, action, context.objects(), context.build_geometry())
        if is_catalogue_edit(action):
            return catalogue_operands(action, context.objects())
        if is_find_action(action):
            choices = tuple(TargetChoice(face.id, f"{owner.name} › {face.name}" if owner else face.name)
                            for owner, face in context.objects().faces())
            return (TimelineOperand(("find",), "Faces to find", choices, selected=action.targets),) if choices else ()
        return ()


def timeline_replacement_values(root, history, action, location, destination):
    """Revalidate a replacement against the history held by the project writer."""
    context = _edit_context(root, history, action)
    if is_build_edit(action):
        return build_operand_edit(context.prefix, action, context.objects(), context.build_geometry(), location, destination)
    if is_catalogue_edit(action):
        approval = inspection_replacement(context, location, destination)
        return catalogue_operand_edit(action, context.document, location, destination, base=context.base, approval=approval)
    raise InvalidMeasurement("This action has no replaceable operand.")


def prepare_retargeted_find(root, history, action, destination, *, cancelled):
    """Recompute a historical Find before exposing its new result."""
    context = _edit_context(root, history, action)
    objects = objects_from_payload(context.document, context.base)
    if not isinstance(destination, (tuple, list)) or any(not isinstance(value, str) for value in destination):
        raise InvalidMeasurement("Choose faces for this Find.")
    original = history.through(action.identity).operations[-1]
    return revise_find(root, action, objects, destination, evidence_key=find_result_key(original), cancelled=cancelled)
