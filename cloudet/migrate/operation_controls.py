"""Interpret saved changes to the replay of earlier operations."""

from dataclasses import replace

from cloudet.data.operations.operation_history import OperationHistory
from cloudet.data.records import InvalidRecord


UNDO_OPERATION = "history.undo"
EDIT_OPERATION = "history.edit"
SUPPRESS_OPERATION = "history.suppress"
DELETE_OPERATION = "history.delete"
_TIMELINE_CHANGES = frozenset((EDIT_OPERATION, SUPPRESS_OPERATION, DELETE_OPERATION))


def is_operation_control(operation):
    """Distinguish a change of replay from an action that edits the project."""
    return operation.kind == UNDO_OPERATION or operation.kind in _TIMELINE_CHANGES


def _is_timeline_change(operation):
    """Recognize a reversible edit, suppression or deletion in the timeline."""
    return operation.kind in _TIMELINE_CHANGES


def _validate_operation_control(operation):
    """Require an unambiguous target and the values for this replay change."""
    if not is_operation_control(operation):
        if operation.kind.startswith("history."):
            raise InvalidRecord(f"Unknown replay change {operation.kind!r}.")
        return
    if len(operation.targets) != 1 or operation.creates or operation.suppressed:
        raise InvalidRecord("A replay change must refer to exactly one earlier action.")
    values = operation.values
    if operation.kind == EDIT_OPERATION:
        if (set(values) != {"targets", "values"} or not isinstance(values["values"], dict)
                or not isinstance(values["targets"], list)
                or any(not isinstance(target, str) or not target.strip() for target in values["targets"])):
            raise InvalidRecord("A timeline edit must give the revised targets and values.")
    elif operation.kind == SUPPRESS_OPERATION:
        if set(values) != {"suppressed"} or type(values["suppressed"]) is not bool:
            raise InvalidRecord("A timeline suppression must give a true or false value.")
    elif values:
        raise InvalidRecord("An undo or deletion must identify only the affected action.")


def _undone_operations(history):
    previous = {}
    undone = set()
    for operation in history.operations:
        _validate_operation_control(operation)
        if operation.kind != UNDO_OPERATION:
            if _is_timeline_change(operation):
                target = previous.get(operation.targets[0])
                if target is None or is_operation_control(target):
                    raise InvalidRecord("A replay change refers to an unknown action.")
            previous[operation.identity] = operation
            continue
        target = operation.targets[0]
        if target not in previous or target in undone:
            raise InvalidRecord("An undo refers to an action that is no longer available.")
        undone.add(target)
    return undone


def apply_saved_controls(history, *, omit_deleted=False):
    """Project an earlier operation sequence onto the steps used by the current replay model."""
    undone = _undone_operations(history)
    revised, deleted = {}, set()
    for operation in history.operations:
        if operation.identity in undone:
            continue
        if not is_operation_control(operation):
            revised[operation.identity] = operation
        elif _is_timeline_change(operation):
            identity = operation.targets[0]
            target = revised.get(identity)
            if target is not None:
                revised[identity] = _revise_action(target, operation)
            if omit_deleted and operation.kind == DELETE_OPERATION:
                deleted.add(identity)
    return OperationHistory(tuple(step for identity, step in revised.items() if identity not in deleted))


def validate_saved_controls(history):
    """Check the values and targets of controls before attempting format conversion."""
    _undone_operations(history)


def history_before_step(history, identity):
    """Select earlier actions and all recorded changes that target those actions."""
    prior = history.through(identity).operations[:-1]
    selected = {operation.identity for operation in prior if not is_operation_control(operation)}
    operations = []
    for operation in history.operations:
        include = operation.targets[0] in selected if is_operation_control(operation) else operation.identity in selected
        if include:
            selected.add(operation.identity)
            operations.append(operation)
    return OperationHistory(tuple(operations))


def _revise_action(target, operation):
    if operation.kind == EDIT_OPERATION:
        return replace(target, targets=operation.values["targets"], values=operation.values["values"])
    suppressed = operation.kind == DELETE_OPERATION or operation.values["suppressed"]
    return replace(target, suppressed=suppressed)
