"""Check the project record, its editing boundary and rollback."""

from contextlib import contextmanager
from dataclasses import replace
import json

import pytest

from cloudet.data.files import PROJECT_UPDATE_DIR, FileVersion, json_bytes, track_publications, write_atomic
from cloudet.data.operations import operation_history
from cloudet.data.operations.find_history import find_result_key, timeline_find_key
from cloudet.data.operations.operation_history import (
    FIND_ACTION, OPERATION_HISTORY, Operation, OperationHistory, OperationHistoryChanged, operation_history_path,
    read_operation_history,
)
from cloudet.data.operations.operation_updates import publish_operations
from cloudet.data.project_updates import project_update
from cloudet.data.records import InvalidRecord, UnsupportedRecord, record_document, write_record
from tests.support.project_records import leave_interrupted_update, save_operation_history, write_earlier_operations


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


@pytest.fixture
def history_with_undo(saved_edit):
    undo = Operation("undo-1", "history.undo", saved_edit.created, targets=(saved_edit.identity,))
    return OperationHistory((saved_edit, undo))


def test_read_refuses_an_earlier_control(project, history_with_undo):
    path = write_earlier_operations(project, history_with_undo)
    original = path.read_bytes()

    with pytest.raises(UnsupportedRecord, match="operation history uses an unsupported format"):
        read_operation_history(project)

    assert path.read_bytes() == original


def test_save_refuses_an_earlier_control(project, history_with_undo):
    with pytest.raises(UnsupportedRecord, match="operation history uses an unsupported format"):
        save_operation_history(project, history_with_undo, expected_version=None)

    assert not operation_history_path(project).exists()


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


_POINT_RECEIPT = {"scan_input_version": "b" * 64, "scan_version_kind": "content", "placed_scans": ["b", "a"]}
_FIND_VALUES = {"adjustment": "adjusted", "assignments": "assigned", "scans": ["b", "a"], "scan_inputs": "b" * 64}


@pytest.mark.parametrize("remove, replace_with, message", [
    (("scans", "scan_inputs"), {}, "does not record the source scans"),
    (("scan_inputs",), {}, "source point content version"),
    (("scans",), {}, "ordered list of source scans"),
    (("scans", "scan_inputs"), {"survey_inputs": [_POINT_RECEIPT]}, "ordered list of source scans"),
    ((), {"scans": ["b", "b"]}, "ordered list of source scans"),
    ((), {"scan_inputs": "b" * 63}, "source point content version"),
    ((), {"survey_inputs": None}, "invalid survey input records"),
    ((), {"survey_inputs": [{"scan_input_version": "b" * 64}]}, "conflicting records"),
    ((), {"survey_inputs": [{**_POINT_RECEIPT, "placed_scans": ["a", "b"]}]}, "conflicting records"),
    ((), {"survey_inputs": [{**_POINT_RECEIPT, "scan_version_kind": "file"}]}, "conflicting records"),
    ((), {"survey_inputs": [_POINT_RECEIPT, {**_POINT_RECEIPT, "scan_input_version": "a" * 64}]}, "conflicting records"),
])
def test_find_history_refuses_conflicting_or_incomplete_source_records(project, remove, replace_with, message):
    valid = Operation("find-1", FIND_ACTION, "2026-01-01T00:00:00Z", values=_FIND_VALUES)
    original = OperationHistory((valid,))
    path = save_operation_history(project, original, expected_version=None)
    before = path.read_bytes()
    values = {key: value for key, value in valid.values.items() if key not in remove}
    values.update(replace_with)
    changed = original.replacing(valid.identity, replace(valid, values=values))
    with pytest.raises(InvalidRecord, match=message):
        save_operation_history(project, changed, expected_version=original.history_version)
    assert path.read_bytes() == before
    write_record(path, OPERATION_HISTORY, changed.record_values(), root=project)
    invalid = path.read_bytes()
    with pytest.raises(InvalidRecord, match=message):
        read_operation_history(project)
    assert path.read_bytes() == invalid


def test_history_keeps_matching_find_receipts_and_non_find_operations(project, saved_edit):
    finder = Operation("find-1", FIND_ACTION, "2026-01-01T00:00:00Z", values={
        **_FIND_VALUES, "survey_inputs": [_POINT_RECEIPT, {"other": "record"}, _POINT_RECEIPT],
    })
    other = replace(saved_edit, values={"survey_inputs": [{"scan_input_version": "old file version"}]})
    expected = OperationHistory((finder, other))
    save_operation_history(project, expected, expected_version=None)
    loaded = read_operation_history(project)
    assert loaded.record_values() == expected.record_values()
    assert timeline_find_key(loaded, "adjusted") == find_result_key(finder)


def test_invalid_find_candidate_does_not_replace_any_published_record(project, saved_edit):
    history = OperationHistory((saved_edit,))
    path = save_operation_history(project, history, expected_version=None)
    targets = tuple(project / name for name in ("objects.json", "face_acquisition.json", "measurement.json"))
    for target in targets:
        target.write_bytes(target.name.encode())
    paths = (path, *targets)
    before = {target: (target.read_bytes(), FileVersion.at_path(target)) for target in paths}
    missing = Operation("find-1", FIND_ACTION, "2026-01-01T00:00:00Z", suppressed=True, values={
        "adjustment": "other", "assignments": "assigned",
    })
    published = []
    with track_publications(lambda _source, destination: published.append(destination)):
        with pytest.raises(InvalidRecord, match="does not record the source scans"):
            with publish_operations(project, history, history.appending((missing,)), targets):
                pytest.fail("The invalid Find entered publication")
    assert not published and not (project / PROJECT_UPDATE_DIR).exists()
    assert before == {target: (target.read_bytes(), FileVersion.at_path(target)) for target in paths}


def test_history_publication_recovers_interrupted_bytes_before_reading(project, saved_edit):
    previous = OperationHistory((saved_edit,))
    path = save_operation_history(project, previous, expected_version=None)
    invalid = previous.appending((Operation("find-1", FIND_ACTION, "2026-01-01T00:00:00Z"),))
    bytes_from_interrupted_update = json_bytes(record_document(OPERATION_HISTORY, invalid.record_values()))
    leave_interrupted_update(project, path, replacement=bytes_from_interrupted_update)
    assert path.read_bytes() == bytes_from_interrupted_update and (project / PROJECT_UPDATE_DIR).is_dir()

    revised = previous.replacing(saved_edit.identity, replace(saved_edit, suppressed=True))
    with publish_operations(project, previous, revised, ()) as provenance:
        assert provenance["history_version"] == revised.history_version
    assert read_operation_history(project) == revised and not (project / PROJECT_UPDATE_DIR).exists()


def test_history_changed_before_backup_is_not_overwritten(project, saved_edit, monkeypatch):
    previous = OperationHistory((saved_edit,))
    path = save_operation_history(project, previous, expected_version=None)
    winner = previous.replacing(saved_edit.identity, replace(saved_edit, suppressed=True))
    winner_document = json_bytes(record_document(OPERATION_HISTORY, winner.record_values()))
    original_update = operation_history.project_update

    @contextmanager
    def another_writer_won(root, targets):
        path.write_bytes(winner_document)
        with original_update(root, targets):
            yield

    monkeypatch.setattr(operation_history, "project_update", another_writer_won)
    candidate = previous.appending((Operation("another-edit", "move point", "2026-01-01T00:00:00Z"),))
    with pytest.raises(OperationHistoryChanged, match="changed"):
        with publish_operations(project, previous, candidate, ()):
            pytest.fail("The competing history was overwritten")
    assert path.read_bytes() == winner_document and read_operation_history(project) == winner
