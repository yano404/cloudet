"""Convert saved catalogue deltas that represented Undo into replay controls."""

from dataclasses import replace

from cloudet.data.files import json_digest
from cloudet.data.operations.catalogue_changes import apply_catalogue_changes
from cloudet.data.operations.catalogue_operations import is_catalogue_edit, replay_catalogue_operations
from cloudet.data.operations.operation_controls import UNDO_OPERATION, effective_actions
from cloudet.data.operations.operation_history import CATALOGUE_UNDO_RECORD, OperationHistory
from cloudet.data.operations.operation_replay import OperationStatus


def convert_catalogue_undos(history, *, base):
    """Keep each saved Undo identity and require a uniquely matching action."""
    if not any(operation.kind == CATALOGUE_UNDO_RECORD for operation in history.operations):
        return history
    operations = []
    for operation in history.operations:
        if operation.kind == CATALOGUE_UNDO_RECORD:
            operation = _convert_undo(OperationHistory(tuple(operations)), operation, base)
        operations.append(operation)
    return OperationHistory(tuple(operations))


def _convert_undo(prefix, undo, base):
    before = replay_catalogue_operations(prefix, base=base)
    try:
        expected = json_digest(apply_catalogue_changes(before.state, undo.values))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Catalogue Undo {undo.identity} has an unreadable change.") from error
    applied = {outcome.identity for outcome in before.outcomes if outcome.status is OperationStatus.APPLIED}
    candidates = [action.identity for action in effective_actions(prefix).values()
                  if action.identity in applied and is_catalogue_edit(action)]
    matches = []
    for identity in candidates:
        replacement = replace(undo, kind=UNDO_OPERATION, targets=(identity,), values={})
        replayed = replay_catalogue_operations(OperationHistory((*prefix.operations, replacement)), base=base)
        if json_digest(replayed.state) != expected:
            continue
        same_outcomes = tuple(item for item in replayed.outcomes[:-1] if item.identity != identity)
        if same_outcomes == tuple(item for item in before.outcomes if item.identity != identity):
            matches.append(replacement)
    if len(matches) != 1:
        reason = "has no matching earlier action" if not matches else "matches more than one earlier action"
        raise ValueError(f"Catalogue Undo {undo.identity} {reason}.")
    return matches[0]
