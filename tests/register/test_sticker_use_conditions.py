"""Silver-dot geometry controls reading, re-enabling and re-exporting a sticker."""

from dataclasses import replace

import pytest

from cloudet.data.formats import MARKERS
from cloudet.data.markers import MarkerSet, Observation, UNUSED_STICKER_NOTE, load_markers, save_markers
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.scans import DevicePosition, Scan, ScanSet, save_scans
from cloudet.data.settings import RegistrationParams
from cloudet.gui.register.observation_rows import load_observation_rows
from cloudet.mark.stickers import StickerCircle, merge_stickers
from cloudet.register.use_switch import set_use
from tests.support.project_records import read_project_json, write_project_record


@pytest.mark.parametrize("state", ["manual exclusion", "missing dot", "inconsistent dot"])
def test_sticker_use_follows_the_current_measurement(tmp_path, state):
    save_scans(tmp_path, ScanSet([Scan("a", "a.ply", fixed=True)]))
    circle = StickerCircle("a", "S001", (4., 5., 6.25), (0., 0., 1.), 0.25, 0.01, "face/cir0",
                           face_xyz=(4., 5., 6.), plane_id=1, circle_index=0)
    valid, = merge_stickers([circle]).markers.observations
    manual = state == "manual exclusion"
    original = replace(valid, use=not manual, note="Glare" if manual else "Prior reading")
    if state == "missing dot":
        original = replace(original, face_xyz=None)
    cone = Observation("a", "T1", (1., 2., 3.), note="Probe")
    path = save_markers(tmp_path, MarkerSet([original, cone]))
    if state == "inconsistent dot":
        record = read_project_json(path)
        record["observations"][0]["xyz"][2] += 0.125
        write_project_record(path, MARKERS, record)
    initial_bytes = path.read_bytes()

    loaded = load_markers(tmp_path)
    reading, probe = loaded.observations
    assert not reading.use and probe == cone and probe.use
    if manual:
        assert reading.note == "Glare"
    else:
        assert "Prior reading" in reading.note and reading.note.count(UNUSED_STICKER_NOTE) == 1
        reason = "without its silver-dot point" if state == "missing dot" else "xyz is not face_xyz + offset_mm * normal"
        assert reason in reading.note
    assert path.read_bytes() == initial_bytes

    rows = {row.kind: row for row in load_observation_rows(tmp_path, RegistrationParams(use_edges=False), None)}
    assert rows["cone"].use and rows["cone"].switchable
    assert not rows["sticker"].use and rows["sticker"].switchable == manual
    assert rows["sticker"].note == reading.note
    if not manual:
        assert rows["sticker"].status == "not used: no silver-dot point (Mark: Measure marker points)"

    redone = merge_stickers([circle], loaded)
    remeasured = redone.by_circle[("a", 1, 0)]
    assert remeasured.use != manual
    assert remeasured.note == ("Glare" if manual else circle.source)

    key = ("sticker", "a", "S001")
    if manual:
        set_use(tmp_path, key, True)
        assert load_markers(tmp_path).observations[0].use
        assert read_operation_history(tmp_path).operations[-1].kind == "register.sticker.use"
    else:
        with pytest.raises(ValueError, match="has no silver-dot point"):
            set_use(tmp_path, key, True)
        assert path.read_bytes() == initial_bytes
        assert read_operation_history(tmp_path) is None
        if state == "missing dot":
            save_markers(tmp_path, loaded)
            assert load_markers(tmp_path).observations[0].note == reading.note
        else:
            with pytest.raises(ValueError, match="a/S001: xyz is not face_xyz"):
                save_markers(tmp_path, loaded)
            assert path.read_bytes() == initial_bytes

    save_markers(tmp_path, redone.markers)
    restored = load_markers(tmp_path)
    assert next(item for item in restored if item.kind == "sticker") == remeasured
    assert next(item for item in restored if item.kind == "cone") == probe


def test_sticker_save_keeps_the_existing_geometry_tolerance(tmp_path):
    sticker = Observation("a", "S001", (1e-6, 0., 0.25), kind="sticker", normal=(0., 0., 1.),
                          offset_mm=0.25, face_xyz=(0., 0., 0.))
    path = save_markers(tmp_path, MarkerSet([sticker]))
    assert load_markers(tmp_path).observations[0].use
    previous = path.read_bytes()
    outside = replace(sticker, xyz=(1.0000001e-6, 0., 0.25))
    with pytest.raises(ValueError, match="a/S001: xyz is not face_xyz"):
        save_markers(tmp_path, MarkerSet([outside]))
    assert path.read_bytes() == previous


def test_residual_identity_is_distinct_from_the_observation_edit_key(tmp_path):
    position = DevicePosition("shared", "Shared position")
    save_scans(tmp_path, ScanSet([Scan("a", "a.ply", fixed=True, position_id=position.id),
                                 Scan("b", "b.ply", position_id=position.id)], (position,)))
    readings = ("first", "second", "unique", "ambiguous", "storage-only")
    markers = ("T1", "T1", "T2", "T3", "T4")
    save_markers(tmp_path, MarkerSet([
        Observation("b", marker, (float(index), 0., 0.), position_id=position.id, reading_id=reading)
        for index, (marker, reading) in enumerate(zip(markers, readings))
    ]))
    document = {"observations": [
        {"scan": "a", "marker": "T1", "residual_mm": [0.999, 0, 0]},
        {"scan": "a", "marker": "T1", "reading_id": "first", "residual_mm": [0.021, 0, 0],
         "test": {"p": 0.1, "dof": 3}},
        {"scan": "a", "marker": "T2", "residual_mm": [0.078, 0, 0]},
        {"scan": "a", "marker": "T3", "residual_mm": [0.031, 0, 0]},
        {"scan": "a", "marker": "T3", "residual_mm": [0.032, 0, 0]},
        {"scan": "b", "marker": "T4", "residual_mm": [0.044, 0, 0]},
    ]}

    rows = load_observation_rows(tmp_path, RegistrationParams(use_edges=False), document)
    assert [row.reading_id for row in rows] == list(readings)
    assert [row.residual for row in rows] == ["21 µm", "", "78 µm", "", ""]
    assert rows[0].p == 0.1 and rows[1].p is None
    assert [row.key for row in rows] == [
        ("cone", "b", "T1", "first"), ("cone", "b", "T1", "second"),
        ("cone", "b", "T2"), ("cone", "b", "T3"), ("cone", "b", "T4"),
    ]
    assert all(row.scans == "a, b" and row.switchable for row in rows)
