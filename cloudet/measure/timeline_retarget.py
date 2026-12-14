"""Resolve a timeline action's replacement operands at its place in history."""

from cloudet.data.files import project_reader
from cloudet.data.object_storage import load_objects, objects_from_payload, objects_path
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import catalogue_seed_document, replay_catalogue_operations
from cloudet.data.operations.operation_controls import deleted_actions, effective_actions
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.recipe_operations import is_build_edit
from cloudet.measure.timeline_build_edit import build_operand_edit, build_operands


def require_timeline_action(root, version, identity):
    """Read the selected action only if it is still at the version the user saw."""
    history = read_operation_history(root)
    if history is None or history.history_version != version:
        raise InvalidMeasurement("The operation history changed. Select the timeline row again.")
    action = effective_actions(history).get(identity)
    if action is None or identity in deleted_actions(history):
        raise InvalidMeasurement("The Measure action is no longer on the timeline.")
    return history, action


def _before_action(history, identity):
    earlier = {operation.identity for operation in history.through(identity).operations[:-1]}
    return history.for_replay(lambda operation: operation.identity in earlier)


def _edit_context(root, history, action):
    prefix = _before_action(history, action.identity)
    document = replay_catalogue_operations(prefix).state or catalogue_seed_document(history)
    objects = (load_objects(root) or Objects() if document is None else
               objects_from_payload(document, objects_path(root).parent, listing=True))
    return prefix, objects


def timeline_replacements(root, version, identity):
    """Offer compatible destinations available before the selected operation."""
    with project_reader(root):
        history, action = require_timeline_action(root, version, identity)
        prefix, objects = _edit_context(root, history, action)
        if is_build_edit(action):
            return build_operands(prefix, action, objects)
        return ()


def timeline_replacement_values(root, history, action, location, destination):
    """Revalidate a replacement against the history held by the project writer."""
    prefix, objects = _edit_context(root, history, action)
    if is_build_edit(action):
        return build_operand_edit(prefix, action, objects, location, destination)
    raise InvalidMeasurement("This action has no replaceable operand.")
