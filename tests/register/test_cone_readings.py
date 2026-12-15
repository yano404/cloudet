"""Persist repeated probe readings and recover their records on failed writes."""

from dataclasses import replace

import pytest

from cloudet.data.files import track_publications
from cloudet.data.markers import MarkerSet, Observation, load_markers, markers_path, save_markers
from cloudet.data.operations.operation_history import OperationHistory, operation_history_path, read_operation_history
from cloudet.data.records import previous_record_path
from cloudet.data.references import references_path
from cloudet.data.scans import load_scans, scans_path
from cloudet.register.reference_points import (
    apply_cone_rows, load_reference_points, parse_rows, reference_observation_rows, save_reference_points, validate_cone_rows,
)
from cloudet.register.position_edits import edit_position, move_cone_file, move_scans, undo_cone_file_move
from cloudet.register.polyworks_cones import apply_mappings, read_polyworks_cones
from cloudet.register.polyworks_import import preview_polyworks, save_polyworks_import, undo_polyworks_import
from cloudet.register.reference_history import replay_probe_values
from cloudet.register.use_switch import set_note, undo_observation
from tests.support.probe_testbed import reference_and_marker_exports


def test_refused_note_restores_backup(reference_and_marker_exports):
    root, _ = reference_and_marker_exports
    state = load_reference_points(root)
    state.references.set_observation("T1", "scan_5", (1.0, 2.0, 3.5))
    save_reference_points(root, state.references, based_on=state.based_on)
    markers = markers_path(root)
    paths = (markers, previous_record_path(markers), references_path(root), operation_history_path(root))
    snapshot = {path: path.read_bytes() if path.exists() else None for path in paths}
    refused = False

    def stop_publication(_staging, target):
        nonlocal refused
        if target == markers and not refused:
            refused = True
            raise OSError("marker publication failed")

    with track_publications(stop_publication), pytest.raises(OSError, match="marker publication failed"):
        set_note(root, ("cone", "scan_5", "T1"), "inspected")

    assert {path: path.read_bytes() if path.exists() else None for path in paths} == snapshot


def test_import_keeps_each_probe_reading(reference_and_marker_exports):
    root, _ = reference_and_marker_exports
    state = load_reference_points(root)
    text = "scan,id,x,y,z,σ,use,note\nscan_5,T1,1,2,3,0.03,true,first\nscan_5,T1,1,2,4,0.03,false,second\n"
    rows, _ = parse_rows(text, source="cones.csv")
    parsed, checks = validate_cone_rows(rows, ["scan_5", "scan_6"], also=state.references)
    assert not [check for check in checks if check.level == "error"]
    edited = apply_cone_rows(state.references, rows, parsed, remove_missing=False)
    save_reference_points(root, edited, based_on=state.based_on)

    repeated = [row for row in load_markers(root) if row.scan == "scan_5" and row.marker == "T1"]
    assert [(row.xyz[2], row.use, row.note) for row in repeated] == [(3.0, True, "first"), (4.0, False, "second")]
    assert len({row.reading_id for row in repeated}) == 2


def test_table_edits_a_single_reading(reference_and_marker_exports):
    root, _ = reference_and_marker_exports
    markers = load_markers(root)
    markers.observations.append(Observation("scan_5", "T1", (1.0, 2.0, 4.0), sigma_mm=0.03))
    save_markers(root, MarkerSet(markers.observations, sigma_mm=markers.sigma_mm))
    state = load_reference_points(root)
    rows = reference_observation_rows(state.references)
    second = next(row for row in rows if row["scan"] == "scan_5" and row["z"] == "4.0")
    second["z"] = "5"
    readings, _ = validate_cone_rows(rows, ["scan_5", "scan_6"])
    edited = apply_cone_rows(state.references, rows, readings)
    save_reference_points(root, edited, based_on=state.based_on)

    saved = {row.reading_id: row.xyz[2] for row in load_markers(root) if row.scan == "scan_5" and row.marker == "T1"}
    assert saved[second["reading_id"]] == 5.0
    assert sorted(saved.values()) == [3.0, 5.0]


def test_partial_import_keeps_other_probe(reference_and_marker_exports):
    root, _ = reference_and_marker_exports
    markers = load_markers(root)
    repeated = Observation("scan_5", "T1", (1.0, 2.0, 4.0), note="keep this reading")
    save_markers(root, MarkerSet([*markers, repeated], sigma_mm=markers.sigma_mm))
    state = load_reference_points(root)
    rows, _ = parse_rows("scan,id,x,y,z,note\nscan_5,T1,1,2,3,checked\n", source="verification.csv")
    parsed, _ = validate_cone_rows(rows, ["scan_5", "scan_6"])
    edited = apply_cone_rows(state.references, rows, parsed, remove_missing=False)
    save_reference_points(root, edited, based_on=state.based_on)

    notes = {row.xyz[2]: row.note for row in load_markers(root) if row.scan == "scan_5" and row.marker == "T1"}
    assert notes == {3.0: "checked", 4.0: "keep this reading"}

@pytest.fixture
def repeat_probe_file(reference_and_marker_exports):
    root, _ = reference_and_marker_exports
    markers = load_markers(root)
    name = "markers_位置 7.txt"
    repeated = [Observation("scan_5", "T7", (1.0, 2.0, height), reading_id=f"probe-{index}",
                            source=f"{name}:{index} (P{index}-T7)", use=index == 1, note=f"row {index}")
                for index, height in enumerate((3.0, 4.0), start=1)]
    save_markers(root, MarkerSet([*markers, *repeated], sigma_mm=markers.sigma_mm))
    return root, name, repeated


def test_file_move_retains_repeated_probes(repeat_probe_file):
    root, name, repeated = repeat_probe_file
    destination = edit_position(root, None, "Right station")
    move_scans(root, destination, ["scan_6"])

    move_cone_file(root, "", name, destination)

    readings = [row for row in load_markers(root) if row.marker == "T7"]
    assert {(row.scan, row.position_id) for row in readings} == {("scan_6", destination)}
    assert [(row.reading_id, row.use, row.note) for row in readings] == [
        (row.reading_id, row.use, row.note) for row in repeated]


def test_move_keeps_retired_stickers(repeat_probe_file):
    root, name, _ = repeat_probe_file
    markers = load_markers(root)
    retired = Observation("scan_5", "Archived", (1.0, 2.0, 3.0), kind="sticker", use=False)
    save_markers(root, replace(markers, retired_stickers=(retired,)))
    destination = edit_position(root, None, "Right station")

    move_cone_file(root, "", name, destination)

    assert load_markers(root).retired_stickers == (retired,)


@pytest.fixture
def moved_probe_file(repeat_probe_file):
    root, name, original = repeat_probe_file
    destination = edit_position(root, None, "Right station")
    move_scans(root, destination, ["scan_6"])
    positions = load_scans(root).positions
    move_cone_file(root, "", name, destination)
    action = read_operation_history(root).latest_undo_candidate()
    return root, original, positions, action.identity


def test_undo_restores_probe_ownership(moved_probe_file):
    root, original, positions, identity = moved_probe_file

    undo_cone_file_move(root, identity)

    assert [row for row in load_markers(root) if row.marker == "T7"] == original
    assert load_scans(root).positions == positions


def test_undo_keeps_an_independent_note(moved_probe_file):
    root, original, _, identity = moved_probe_file
    state = load_reference_points(root)
    state.references.change_reading("T7", "scan_6", original[0].reading_id, note="new reason")
    save_reference_points(root, state.references, based_on=state.based_on)

    undo_cone_file_move(root, identity)

    reading = next(row for row in load_markers(root) if row.reading_id == original[0].reading_id)
    assert reading.note == "new reason"


def test_failed_undo_keeps_move_records(moved_probe_file):
    root, _, _, identity = moved_probe_file
    markers = markers_path(root)
    paths = (markers, previous_record_path(markers), references_path(root), scans_path(root), operation_history_path(root))
    before = {path: path.read_bytes() for path in paths}
    refused = False

    def stop_scan_write(_staging, target):
        nonlocal refused
        if target == scans_path(root) and not refused:
            refused = True
            raise OSError("scan publication failed")

    with track_publications(stop_scan_write), pytest.raises(OSError, match="scan publication failed"):
        undo_cone_file_move(root, identity)

    assert {path: path.read_bytes() for path in paths} == before


def test_polyworks_keeps_independent_probes(repeat_probe_file):
    root, _, repeated = repeat_probe_file
    path = root / "markers_位置 6.txt"
    path.write_text("P1-T6,1,2,3\nP2-T6,1,2,4\n", encoding="utf-8")
    preview = preview_polyworks(root, [path])
    scans, chosen = apply_mappings(preview.scans, preview.proposals)
    readings = read_polyworks_cones(chosen, scans)

    save_polyworks_import(root, preview, chosen, readings.observations)

    stored = load_markers(root).observations
    assert {row.reading_id for row in stored if row.marker == "T7"} == {row.reading_id for row in repeated}
    assert sorted(row.xyz[2] for row in stored if row.marker == "T6") == [3.0, 4.0]


def _confirm_import(root, path):
    preview = preview_polyworks(root, [path])
    scans, chosen = apply_mappings(preview.scans, preview.proposals)
    readings = read_polyworks_cones(chosen, scans)
    save_polyworks_import(root, preview, chosen, readings.observations)
    return read_operation_history(root).latest_undo_candidate().identity


@pytest.fixture
def confirmed_file(reference_and_marker_exports):
    root, _ = reference_and_marker_exports
    path = root / "markers_位置 6.txt"
    path.write_text("P1-T6,1,2,3\nP2-T6,1,2,4\n", encoding="utf-8")
    before = load_scans(root)
    identity = _confirm_import(root, path)
    return root, path, before, identity


def test_import_undo_without_source(confirmed_file):
    root, path, _, identity = confirmed_file
    path.unlink()

    undo_polyworks_import(root, identity)

    assert not [row for row in load_markers(root) if row.marker == "T6"]


def test_import_undo_restores_positions(confirmed_file):
    root, _, before, identity = confirmed_file

    undo_polyworks_import(root, identity)

    assert load_scans(root) == before


def test_reimport_undo_restores_values(confirmed_file):
    root, path, _, _ = confirmed_file
    before = [row for row in load_markers(root) if row.marker == "T6"]
    path.write_text("P1-T6,1,2,6\nP2-T6,1,2,4\n", encoding="utf-8")
    identity = _confirm_import(root, path)

    undo_polyworks_import(root, identity)

    assert [row for row in load_markers(root) if row.marker == "T6"] == before


def test_reimport_undo_keeps_note(confirmed_file):
    root, path, _, _ = confirmed_file
    path.write_text("P1-T6,1,2,6\nP2-T6,1,2,4\n", encoding="utf-8")
    identity = _confirm_import(root, path)
    state = load_reference_points(root)
    reading = state.references.point("T6").observations[0]
    state.references.change_reading("T6", "scan_6", reading.reading_id, note="reviewed after import")
    save_reference_points(root, state.references, based_on=state.based_on)

    undo_polyworks_import(root, identity)

    kept = next(row for row in load_markers(root) if row.reading_id == reading.reading_id)
    assert kept.note == "reviewed after import"


@pytest.fixture
def imported_then_moved(confirmed_file):
    root, path, _, _ = confirmed_file
    imported = next(row for row in load_markers(root) if row.marker == "T6")
    destination = edit_position(root, None, "Other station")
    move_scans(root, destination, ["scan_5"])
    move_cone_file(root, imported.position_id, path.name, destination)
    return root, imported, destination


def test_replay_tracks_import_then_move(imported_then_moved):
    root, imported, destination = imported_then_moved

    history = read_operation_history(root)
    probe = replay_probe_values(history, (imported.reading_id,))[imported.reading_id]["reading"]

    assert (probe["scan"], probe["position_id"]) == ("scan_5", destination)


def test_replay_reads_placement_only_moves(imported_then_moved):
    root, imported, destination = imported_then_moved
    history = read_operation_history(root)
    action = replace(history.operations[-1], values={
        "cone_placements": {imported.reading_id: {"marker": "T6", "scan": "scan_5", "position_id": destination}},
        "input_cone_placements": {},
    })
    previous_shape = OperationHistory((*history.operations[:-1], action))

    probe = replay_probe_values(previous_shape, (imported.reading_id,))[imported.reading_id]["reading"]

    assert (probe["scan"], probe["position_id"]) == ("scan_5", destination)


def test_replay_tracks_note_after_move(imported_then_moved):
    root, imported, _ = imported_then_moved
    set_note(root, ("cone", "scan_5", "T6", imported.reading_id), "after moving")

    history = read_operation_history(root)
    probe = replay_probe_values(history, (imported.reading_id,))[imported.reading_id]["reading"]

    assert probe["note"] == "after moving"


def test_replay_tracks_undone_note(imported_then_moved):
    root, imported, _ = imported_then_moved
    set_note(root, ("cone", "scan_5", "T6", imported.reading_id), "after moving")
    action = read_operation_history(root).latest_undo_candidate()
    undo_observation(root, action.identity)

    history = read_operation_history(root)
    probe = replay_probe_values(history, (imported.reading_id,))[imported.reading_id]["reading"]

    assert probe.get("note", "") == imported.note
