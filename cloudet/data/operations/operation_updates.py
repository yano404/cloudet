"""Publish operation history and its derived project records together."""

from contextlib import contextmanager
from dataclasses import dataclass
from uuid import uuid4

from cloudet.data.files import capture_reads, project_writer, read_bytes
from cloudet.data.operations.operation_controls import UNDO_OPERATION
from cloudet.data.operations.operation_history import (
    Operation, OperationHistory, OperationHistoryChanged, operation_history_path, read_operation_history,
    save_operation_history,
)
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.project_updates import project_update
from cloudet.data.records import edit_timestamp, record_input


def record_operation(kind, *, targets=(), values=None, creates=()):
    """Assign one occurrence its permanent identity and recording time."""
    return Operation(uuid4().hex, kind, edit_timestamp(), targets, {} if values is None else values, creates)


@dataclass(frozen=True)
class OperationUndo:
    """The current history and the one action to remove from its projection."""

    history: OperationHistory
    original: Operation
    reversal: Operation

    @property
    def revised(self):
        """The history from which the project will be rebuilt."""
        return OperationHistory((*self.history.operations, self.reversal))

    def require_applied(self, outcomes, message):
        """Refuse to undo an action that did not contribute to the current result."""
        if not any(item.identity == self.original.identity and item.status is OperationStatus.APPLIED for item in outcomes):
            raise OperationHistoryChanged(message)


@contextmanager
def undo_operation(root, identity, eligible):
    """Lock and validate a saved action before projecting and publishing its inverse."""
    with project_writer(root):
        history = read_operation_history(root) or OperationHistory()
        original = next((operation for operation in history.operations if operation.identity == identity), None)
        if original is None or not eligible(original) or original.suppressed or identity in history.undone_ids:
            raise OperationHistoryChanged("This action is no longer available to undo.")
        yield OperationUndo(history, original, record_operation(UNDO_OPERATION, targets=(identity,)))


@contextmanager
def publish_operations(root, previous, operations, targets):
    """Roll back the projected records if appending the operations fails."""
    prefix = () if previous is None else previous.operations
    history = OperationHistory((*prefix, *operations))
    expected = None if previous is None else previous.history_version
    with project_writer(root):
        current = read_operation_history(root)
        if (None if current is None else current.history_version) != expected:
            raise OperationHistoryChanged("The operation history changed. Read it before saving again.")
        path = operation_history_path(root)
        with project_update(root, (*targets, path)):
            save_operation_history(root, history, expected_version=expected)
            with capture_reads(isolated=True):
                provenance = record_input("operations", path.name, read_bytes(path))
            yield {**provenance, "history_version": history.history_version,
                   "operation": history.operations[-1].identity}
