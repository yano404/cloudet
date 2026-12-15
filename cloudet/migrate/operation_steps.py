"""Recover the current sequence from saved replay controls."""

from cloudet.data.operations.inspection_evidence import needs_inspection_point_version, record_inspection_point_steps
from cloudet.data.operations.find_history import is_find_action, pin_revised_find_scope
from cloudet.data.operations.operation_history import OperationHistory
from cloudet.migrate.operation_controls import apply_saved_controls


def has_trial_steps(history):
    """Recognize a saved sequence that still contains editing controls."""
    return any(operation.kind.startswith("history.") for operation in history.operations)


def current_steps(history):
    """Keep each surviving operation once with its confirmed values."""
    originals = {operation.identity: operation for operation in history.operations}
    steps = []
    for step in apply_saved_controls(history, omit_deleted=True).operations:
        if is_find_action(step):
            step = pin_revised_find_scope(originals[step.identity], step)
        if needs_inspection_point_version(step):
            prefix = OperationHistory(history.through(step.identity).operations[:-1])
            step = record_inspection_point_steps(apply_saved_controls(prefix, omit_deleted=True), step)
        steps.append(step)
    return OperationHistory(tuple(steps))
