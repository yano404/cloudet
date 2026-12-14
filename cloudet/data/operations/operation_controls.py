"""Interpret saved changes to the replay of earlier operations."""

from dataclasses import replace

from cloudet.data.records import InvalidRecord


UNDO_OPERATION = "history.undo"
EDIT_OPERATION = "history.edit"
SUPPRESS_OPERATION = "history.suppress"
DELETE_OPERATION = "history.delete"
_TIMELINE_CHANGES = frozenset((EDIT_OPERATION, SUPPRESS_OPERATION, DELETE_OPERATION))


def is_operation_control(operation):
    """Distinguish a change of replay from an action that edits the project."""
    return operation.kind == UNDO_OPERATION or operation.kind in _TIMELINE_CHANGES


def is_timeline_change(operation):
    """Recognize a reversible edit, suppression or deletion in the timeline."""
    return operation.kind in _TIMELINE_CHANGES


def validate_operation_control(operation):
    """Require an unambiguous target and the values for this replay change."""
    if not is_operation_control(operation):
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


def effective_actions(history):
    """Apply timeline changes to their actions while retaining the original IDs."""
    revised = {}
    for operation in history.operations:
        if operation.identity in history.undone_ids:
            continue
        if not is_operation_control(operation):
            revised[operation.identity] = operation
        elif is_timeline_change(operation):
            identity = operation.targets[0]
            target = revised.get(identity)
            if target is not None:
                revised[identity] = _revise_action(target, operation)
    return revised


def deleted_actions(history):
    """Return actions left out of the current timeline by a surviving deletion."""
    return {operation.targets[0] for operation in history.operations
            if operation.kind == DELETE_OPERATION and operation.identity not in history.undone_ids}


def _revise_action(target, operation):
    if operation.kind == EDIT_OPERATION:
        return replace(target, targets=operation.values["targets"], values=operation.values["values"])
    suppressed = operation.kind == DELETE_OPERATION or operation.values["suppressed"]
    return replace(target, suppressed=suppressed)
