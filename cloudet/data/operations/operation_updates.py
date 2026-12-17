"""Publish operation history and its derived project records together."""

from contextlib import contextmanager
from uuid import uuid4

from cloudet.data.files import capture_reads, read_bytes
from cloudet.data.operations.operation_history import Operation, publish_operation_history
from cloudet.data.records import edit_timestamp, record_input


def record_operation(kind, *, targets=(), values=None, creates=()):
    """Assign one occurrence its permanent identity and recording time."""
    return Operation(uuid4().hex, kind, edit_timestamp(), targets, {} if values is None else values, creates)


@contextmanager
def publish_operations(root, previous, history, targets):
    """Publish the current operation sequence and its projected records together."""
    expected = None if previous is None else previous.history_version
    with publish_operation_history(root, history, expected_version=expected, targets=targets) as path:
        with capture_reads(isolated=True):
            provenance = record_input("operations", path.name, read_bytes(path))
        yield {**provenance, "history_version": history.history_version,
               "operation": history.operations[-1].identity}
