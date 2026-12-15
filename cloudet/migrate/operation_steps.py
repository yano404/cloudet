"""Recover the current sequence from saved replay controls."""

from cloudet.data.operations.inspection_evidence import needs_inspection_point_version, record_inspection_point_steps
from cloudet.data.operations.find_history import is_find_action, pin_revised_find_scope
from cloudet.data.operations.operation_controls import deleted_actions, effective_actions, is_operation_control
from cloudet.data.operations.operation_history import OperationHistory


def has_trial_steps(history):
    """Recognize a saved sequence that still contains editing controls."""
    return any(is_operation_control(operation) for operation in history.operations)


def current_steps(history):
    """Keep each surviving operation once with its confirmed values."""
    deleted = deleted_actions(history)
    originals = {operation.identity: operation for operation in history.operations}
    steps = []
    for step in effective_actions(history).values():
        if step.identity in deleted:
            continue
        if is_find_action(step):
            step = pin_revised_find_scope(originals[step.identity], step)
        if needs_inspection_point_version(step):
            prefix = OperationHistory(history.through(step.identity).operations[:-1])
            step = record_inspection_point_steps(prefix, step)
        steps.append(step)
    return OperationHistory(tuple(steps))
