"""Check the project record, its editing boundary and rollback."""

from dataclasses import replace
import json

import pytest

from cloudet.data.files import write_atomic
from cloudet.data.operations.operation_history import (
    Operation, OperationHistory, OperationHistoryChanged, operation_history_path, read_operation_history,
    save_operation_history,
)
from cloudet.data.project_updates import project_update
from cloudet.data.records import InvalidRecord


@pytest.fixture
def saved_edit():
    return Operation("edit-1", "move point", "2026-01-01T00:00:00Z",
                     targets=("point-1", "face-1"), values={"offset": [1.0, 2.0]}, creates=("assignment-1",))


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    return root


def test_missing_record_remains_absent(project):
    assert read_operation_history(project) is None
    assert not list(project.iterdir())


def test_round_trip_preserves_fields(project, saved_edit):
    original = OperationHistory((replace(saved_edit, suppressed=True),))
    path = save_operation_history(project, original, expected_version=None)

    assert path == operation_history_path(project)
    assert read_operation_history(project) == original


def test_wrong_writer_version_is_refused(project, saved_edit):
    initial = OperationHistory((saved_edit,))
    path = save_operation_history(project, initial, expected_version=None)
    winner = OperationHistory((replace(saved_edit, suppressed=True),))
    save_operation_history(project, winner, expected_version=initial.history_version)
    original = path.read_bytes()

    with pytest.raises(OperationHistoryChanged, match="changed"):
        save_operation_history(project, OperationHistory(), expected_version=initial.history_version)

    assert path.read_bytes() == original


def test_interrupted_update_restores_records(project, saved_edit):
    original = OperationHistory((saved_edit,))
    path = save_operation_history(project, original, expected_version=None)
    result = project / "result.json"
    result.write_bytes(b"old result")
    before = path.read_bytes(), result.read_bytes()

    with pytest.raises(OSError, match="interrupted"):
        with project_update(project, (path, result)):
            save_operation_history(project, OperationHistory(), expected_version=original.history_version)
            write_atomic(result, lambda output: output.write(b"new result"))
            raise OSError("interrupted")

    assert (path.read_bytes(), result.read_bytes()) == before


def test_repeated_edit_identity_is_refused(saved_edit):
    with pytest.raises(InvalidRecord, match="Operation IDs"):
        OperationHistory((saved_edit, saved_edit))


def test_created_id_cannot_repeat(saved_edit):
    with pytest.raises(InvalidRecord, match="Created identities"):
        OperationHistory((saved_edit, replace(saved_edit, identity="edit-2")))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("created", "2026-01-01T00:00:00", "in UTC"),
        ("targets", "face-1", "list of identities"),
        ("values", {"offset": float("inf")}, "finite JSON values"),
        ("suppressed", "false", "true or false"),
    ],
)
def test_invalid_field_is_refused(project, saved_edit, field, value, message):
    path = save_operation_history(project, OperationHistory((saved_edit,)), expected_version=None)
    doc = json.loads(path.read_text())
    doc["body"]["operations"][0][field] = value
    path.write_text(json.dumps(doc))

    with pytest.raises(InvalidRecord, match=message):
        read_operation_history(project)
