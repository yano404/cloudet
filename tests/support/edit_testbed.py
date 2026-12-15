"""Capture the published records of one test action for session Undo."""

from cloudet.data.operations.operation_controls import DELETE_OPERATION
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.project_updates import capture_project_edit
from cloudet.measure.history.changes import change_measure_action


def recorded_edit(root, edit, *args, **kwargs):
    with capture_project_edit(root) as records:
        result = edit(root, *args, **kwargs)
    return result, records


def delete_measure_step(root, identity):
    """Remove a step from the current Measure timeline."""
    history = read_operation_history(root)
    return change_measure_action(root, history.history_version, identity, DELETE_OPERATION)
