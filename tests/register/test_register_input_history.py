"""Accept changed Register inputs only with an explicit saved edit."""

from dataclasses import replace

import pytest

from cloudet.data.files import InterruptedProjectUpdate
from tests.support.edit_testbed import recorded_edit
from cloudet.data.markers import load_markers, save_markers
from cloudet.data.operations.operation_history import is_register_input, read_operation_history
from cloudet.data.operations.register_inputs import RegisterInput, register_input_values
from cloudet.data.references import RefPoint, References, World
from cloudet.data.scans import ScanSet, load_scans, save_scans
from cloudet.register.position_edits import edit_position
from cloudet.register.reference_edits import save_reference_edit
from cloudet.register.reference_points import import_world, load_reference_points, save_reference_points
from cloudet.register.use_switch import set_note
from tests.support.probe_testbed import reference_and_marker_exports


@pytest.fixture
def changed_position(tmp_path):
    save_scans(tmp_path, ScanSet())
    position, created = recorded_edit(tmp_path, edit_position, None, "Near")
    saved = load_scans(tmp_path)
    renamed = replace(saved.positions[0], name="Changed on disk")
    save_scans(tmp_path, replace(saved, positions=(renamed,)))
    return tmp_path, position, created


def test_position_conflict_blocks_undo(changed_position):
    _, _, created = changed_position

    with pytest.raises(InterruptedProjectUpdate, match="scans.json changed"):
        created.restore_records(undo=True)


def test_edit_records_one_import(changed_position):
    root, position, _ = changed_position
    edit_position(root, position, "Confirmed")
    earlier, edited = read_operation_history(root).operations[-2:]

    assert is_register_input(earlier)
    assert register_input_values(earlier, RegisterInput.POSITIONS)["positions"][0]["name"] == "Changed on disk"
    assert "input_positions" not in edited.values


def test_undo_keeps_the_imported_position(changed_position):
    root, position, _ = changed_position
    _, edit = recorded_edit(root, edit_position, position, "Confirmed")

    edit.restore_records(undo=True)

    assert load_scans(root).positions[0].name == "Changed on disk"


def test_import_blocks_earlier_undo(changed_position):
    root, position, created = changed_position
    _, edit = recorded_edit(root, edit_position, position, "Confirmed")
    edit.restore_records(undo=True)

    with pytest.raises(InterruptedProjectUpdate, match="scans.json changed"):
        created.restore_records(undo=True)


def test_undo_keeps_imported_world(reference_and_marker_exports):
    root, _ = reference_and_marker_exports
    state = load_reference_points(root)
    project = import_world(state.references, References([RefPoint("T1", World((1.0, 2.0, 3.0)))]))
    save_reference_edit(root, state, project, [], filename="world.csv")
    state = load_reference_points(root)
    state.references.set_world("T1", (1.0, 2.0, 4.0))
    save_reference_points(root, state.references, based_on=state.based_on)
    state = load_reference_points(root)
    project = import_world(state.references, References([RefPoint("T1", World((1.0, 2.0, 5.0)))]))
    _, edit = recorded_edit(root, save_reference_edit, state, project, [], filename="world.csv")

    edit.restore_records(undo=True)

    assert load_reference_points(root).references.point("T1").world.xyz == (1.0, 2.0, 4.0)


def test_confirmed_probe_keeps_new_source(reference_and_marker_exports):
    root, _ = reference_and_marker_exports
    markers = load_markers(root)
    reading = next(row for row in markers if (row.scan, row.marker) == ("scan_5", "T1"))
    key = ("cone", reading.scan, reading.marker, reading.reading_id)
    set_note(root, key, "Initial note")
    latest = load_markers(root)
    replacement = replace(reading, xyz=(1.0, 2.0, 5.0), note="Initial note")
    save_markers(root, replace(latest, observations=[replacement if row.reading_id == reading.reading_id else row
                                                    for row in latest]))

    set_note(root, key, "Confirmed again")

    imported, action = read_operation_history(root).operations[-2:]
    accepted, = register_input_values(imported, RegisterInput.CHOICES)
    assert accepted["source_version"] == action.values["source_version"]
