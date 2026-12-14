"""Persist repeated probe readings and recover their records on failed writes."""

import pytest

from cloudet.data.files import track_publications
from cloudet.data.markers import MarkerSet, Observation, load_markers, markers_path, save_markers
from cloudet.data.operations.operation_history import operation_history_path
from cloudet.data.records import previous_record_path
from cloudet.data.references import references_path
from cloudet.register.reference_points import (
    apply_cone_rows, load_reference_points, parse_rows, reference_observation_rows, save_reference_points, validate_cone_rows,
)
from cloudet.register.use_switch import set_note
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
