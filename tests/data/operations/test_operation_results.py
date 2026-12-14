"""Check the calculation key against its actual inputs and options."""

from dataclasses import replace

import pytest

from cloudet.data.operations.operation_history import Operation, OperationHistory
from cloudet.data.operations.operation_results import operation_result_key


@pytest.fixture
def find_face():
    return Operation("find-1", "find face", "2026-01-01T00:00:00Z",
                     targets=("face-1",), values={"band_mm": 3.0})


def test_key_ignores_unrelated_edits(find_face):
    other = Operation("rename-1", "rename", "2026-01-01T00:00:00Z", targets=("face-2",), values={"name": "Top"})
    before = OperationHistory((find_face,))
    after = OperationHistory((other, replace(find_face, created="2026-01-01T01:00:00Z")))
    inputs = {"face-1": "source-a"}
    version = 1

    assert before.history_version != after.history_version
    assert operation_result_key(before.operations[-1], inputs, calculation_version=version) == operation_result_key(
        after.operations[-1], inputs, calculation_version=version)


@pytest.mark.parametrize(("field", "updated"), [("targets", ("face-2",)), ("values", {"band_mm": 6.0})])
def test_edit_values_change_the_key(find_face, field, updated):
    inputs = {"face-1": "source-a"}
    key = operation_result_key(find_face, inputs, calculation_version=1)

    assert operation_result_key(replace(find_face, **{field: updated}), inputs, calculation_version=1) != key


def test_changed_input_changes_the_key(find_face):
    before = operation_result_key(find_face, {"face-1": "source-a"}, calculation_version=1)
    after = operation_result_key(find_face, {"face-1": "source-b"}, calculation_version=1)

    assert before != after


def test_key_tracks_the_calculation_version(find_face):
    inputs = {"face-1": "source-a"}
    assert operation_result_key(find_face, inputs, calculation_version=1) != operation_result_key(
        find_face, inputs, calculation_version=2)
