"""Check ordered, reproducible reconstruction of a project state."""

from dataclasses import replace

import pytest

from cloudet.data.operations.operation_history import Operation, OperationHistory
from cloudet.data.operations.operation_replay import OperationStatus, OperationUnavailable, replay_operations
from cloudet.data.records import UnsupportedRecord


@pytest.fixture
def rename_steps():
    first = Operation("edit-1", "rename", "2026-01-01T00:00:00Z", targets=("face-1",), values={"name": "Floor"})
    return first, replace(first, identity="edit-2", values={"name": "Front"})


def rename(state, edit):
    target, = edit.targets
    if target not in state:
        raise OperationUnavailable(f"{target} is missing")
    return {**state, target: edit.values["name"]}


def test_same_inputs_reproduce_the_state(rename_steps):
    history = OperationHistory(rename_steps)
    initial = {"face-1": "Initial"}
    first = replay_operations(initial, history, {"rename": rename})
    second = replay_operations(initial, history, {"rename": rename})

    assert first == second
    assert second.state == {"face-1": "Front"}
    assert initial == {"face-1": "Initial"}


def test_stops_at_the_chosen_edit(rename_steps):
    history = OperationHistory(rename_steps)
    result = replay_operations({"face-1": "Initial"}, history, {"rename": rename}, through="edit-1")

    assert result.state == {"face-1": "Floor"}
    assert result.history_version == history.through("edit-1").history_version


def test_suppressed_edit_can_be_reapplied(rename_steps):
    first, second = rename_steps
    initial = {"face-1": "Initial"}
    suppressed = OperationHistory((first, replace(second, suppressed=True)))
    before = replay_operations(initial, suppressed, {"rename": rename})
    after = replay_operations(initial, OperationHistory(rename_steps), {"rename": rename})

    assert before.outcomes[-1].status is OperationStatus.SUPPRESSED
    assert before.state["face-1"] == "Floor"
    assert after.state["face-1"] == "Front"


def test_missing_target_leaves_later_edits(rename_steps):
    first, second = rename_steps
    history = OperationHistory((replace(first, targets=("gone",)), second))
    result = replay_operations({"face-1": "Initial"}, history, {"rename": rename})

    assert result.outcomes[0].status is OperationStatus.UNAVAILABLE
    assert result.outcomes[0].reason == "gone is missing"
    assert result.state == {"face-1": "Front"}


def test_unknown_kind_prevents_any_edit(rename_steps):
    first, second = rename_steps
    history = OperationHistory((first, replace(second, kind="unknown")))
    applied = []
    with pytest.raises(UnsupportedRecord, match="unknown kind"):
        replay_operations({}, history, {"rename": lambda state, edit: applied.append(edit)})

    assert not applied
