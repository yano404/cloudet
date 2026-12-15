"""Restore manually entered probe and world values from saved actions."""

import pytest

from cloudet.data.files import InterruptedProjectUpdate
from cloudet.data.markers import load_markers
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.references import RefPoint, References, World
from cloudet.register.reference_edits import save_reference_edit
from tests.support.edit_testbed import recorded_edit
from cloudet.register.reference_points import (
    apply_cone_rows, import_world, load_reference_points, parse_rows, reference_observation_rows,
    save_reference_points, validate_cone_rows,
)
from tests.support.probe_testbed import reference_and_marker_exports


def _save_table(root, state, rows, *, filename=None):
    parsed, checks = validate_cone_rows(rows, ("scan_5", "scan_6"))
    assert not [check for check in checks if check.level == "error"]
    edits = []
    projected = apply_cone_rows(state.references, rows, parsed, remove_missing=filename is None, probe_edits=edits)
    _, recorded = recorded_edit(root, save_reference_edit, state, projected, edits, filename=filename)
    return recorded


def test_deleted_probe_returns_to_its_slot(reference_and_marker_exports):
    root, _ = reference_and_marker_exports
    before = list(load_markers(root))
    state = load_reference_points(root)
    rows = reference_observation_rows(state.references)
    rows.pop(0)
    action = _save_table(root, state, rows)

    action.restore_records(undo=True)

    assert list(load_markers(root)) == before


def test_undo_restores_probe_before_csv(reference_and_marker_exports):
    root, _ = reference_and_marker_exports
    state = load_reference_points(root)
    rows = reference_observation_rows(state.references)
    rows[0]["z"] = "3.5"
    _save_table(root, state, rows)
    before = read_operation_history(root)
    state = load_reference_points(root)
    imported, _ = parse_rows("scan,id,x,y,z\nscan_5,T1,1,2,3.9\n", source="external.csv")
    action = _save_table(root, state, imported, filename="external.csv")

    action.restore_records(undo=True)

    current = next(row for row in load_markers(root) if row.scan == "scan_5" and row.marker == "T1")
    assert current.xyz[2] == 3.5
    assert read_operation_history(root) == before


def test_undo_returns_previous_world_value(reference_and_marker_exports):
    root, _ = reference_and_marker_exports
    for height in (3.0, 4.0):
        state = load_reference_points(root)
        project = import_world(state.references, References([RefPoint("T1", World((1.0, 2.0, height)))]))
        _, edit = recorded_edit(root, save_reference_edit, state, project, [], filename="world.csv")

    edit.restore_records(undo=True)

    assert load_reference_points(root).references.point("T1").world.xyz == (1.0, 2.0, 3.0)


def test_undo_refuses_concurrent_world_edit(reference_and_marker_exports):
    root, _ = reference_and_marker_exports
    state = load_reference_points(root)
    accepted = import_world(state.references, References([RefPoint("T1", World((1.0, 2.0, 3.0)))]))
    _, edit = recorded_edit(root, save_reference_edit, state, accepted, [], filename="world.csv")
    state = load_reference_points(root)
    state.references.set_world("T1", (4.0, 5.0, 6.0))
    save_reference_points(root, state.references, based_on=state.based_on)

    with pytest.raises(InterruptedProjectUpdate, match="references.json changed"):
        edit.restore_records(undo=True)
