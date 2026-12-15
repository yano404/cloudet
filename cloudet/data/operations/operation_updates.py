"""Publish operation history and its derived project records together."""

from contextlib import contextmanager
from uuid import uuid4

from cloudet.data.files import capture_reads, project_writer, read_bytes
from cloudet.data.operations.operation_controls import is_operation_control
from cloudet.data.operations.operation_history import (
    Operation, OperationHistoryChanged, operation_history_path, read_operation_history,
    save_operation_history,
)
from cloudet.data.project_updates import project_update
from cloudet.data.records import UnsupportedRecord, edit_timestamp, record_input


def record_operation(kind, *, targets=(), values=None, creates=()):
    """Assign one occurrence its permanent identity and recording time."""
    return Operation(uuid4().hex, kind, edit_timestamp(), targets, {} if values is None else values, creates)


@contextmanager
def publish_operations(root, previous, history, targets):
    """Publish the current operation sequence and its projected records together."""
    if any(is_operation_control(operation) for operation in history.operations):
        raise UnsupportedRecord("The operation history needs conversion. Run cloudet migrate.")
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
