"""Current observations reject incorrectly typed values before domain conversion."""

import numpy as np
import pytest

from cloudet.data.formats import MARKERS, PHOTOGRAMMETRY, encode_payload, store_payload
from cloudet.data.markers import load_markers, markers_path, parse_markers_text, save_markers
from cloudet.data.marker_types import MarkerSet, Observation
from cloudet.data.operations.operation_history import PROJECT_SEED, OperationHistory
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.photo_edits import EDIT_PHOTOGRAMMETRY, IMPORT_PHOTOGRAMMETRY
from cloudet.data.photo_tables import parse_photogrammetry_text
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, photogrammetry_path, save_photogrammetry
from cloudet.data.project_updates import project_update
from cloudet.data.records import previous_record_path, write_record
from cloudet.register.observation_history import replay_observation_choice
from tests.support.photo_replay import replay_photo_registration
from cloudet.register.reference_history import replay_probe_values


def _marker():
    return {"scan": "A", "marker": "123", "xyz": [1, 2.5, 3]}


def _photo():
    return {"name": "123", "xyz": [1, 2.5, 3]}


@pytest.mark.parametrize(("kind", "field", "value", "location"), [
    (MARKERS, "xyz", [True, 2., 3.], r"observations\[0\]\.xyz\[0\]"),
    (MARKERS, "normal", [1, False, 0.], r"observations\[0\]\.normal\[1\]"),
    (MARKERS, "xyz_detect", [1, 2., True], r"observations\[0\]\.xyz_detect\[2\]"),
    (MARKERS, "face_xyz", [1, True, 3.], r"observations\[0\]\.face_xyz\[1\]"),
    (MARKERS, "marker", 123, r"observations\[0\]\.marker"),
    (MARKERS, "sigma_mm", "0.125", r"observations\[0\]\.sigma_mm"),
    (MARKERS, "sigma_mm", True, r"observations\[0\]\.sigma_mm"),
    (PHOTOGRAMMETRY, "xyz", [True, 2., 3.], r"points\[0\]\.xyz\[0\]"),
    (PHOTOGRAMMETRY, "name", 123, r"points\[0\]\.name"),
    (PHOTOGRAMMETRY, "sigma_mm", "0.125", r"points\[0\]\.sigma_mm"),
    (PHOTOGRAMMETRY, "sigma_mm", True, r"points\[0\]\.sigma_mm"),
    (PHOTOGRAMMETRY, "covariance", [[True, 0., 0.], [0., 2., 0.], [0., 0., 3.]],
     r"points\[0\]\.covariance\[0\]\[0\]"),
])
def test_current_reader_and_writer_check_original_observation_values(tmp_path, kind, field, value, location):
    if kind is MARKERS:
        key, factory, path_for, load = "observations", _marker, markers_path, load_markers
    else:
        key, factory, path_for, load = "points", _photo, photogrammetry_path, load_photogrammetry
    valid = {key: [factory()]}
    invalid = {key: [{**factory(), field: value}]}
    path = path_for(tmp_path)
    store_payload(path, kind, {**valid, "sigma_mm": .125}, root=tmp_path, backup_previous=True)
    store_payload(path, kind, valid, root=tmp_path, backup_previous=True)
    backup = previous_record_path(path)
    old = path.read_bytes(), backup.read_bytes()

    with pytest.raises(ValueError, match=location):
        store_payload(path, kind, invalid, root=tmp_path, backup_previous=True)

    assert (path.read_bytes(), backup.read_bytes()) == old
    write_record(path, kind, encode_payload(kind, invalid), root=tmp_path)
    damaged = path.read_bytes()
    with pytest.raises(ValueError, match=location):
        load(tmp_path)

    assert path.read_bytes() == damaged


@pytest.mark.parametrize("kind,key,factory", [(MARKERS, "observations", _marker), (PHOTOGRAMMETRY, "points", _photo)])
def test_current_observation_table_default_is_numeric(tmp_path, kind, key, factory):
    path = tmp_path / "observations.json"
    with pytest.raises(ValueError, match=r"\.sigma_mm: expected a number"):
        store_payload(path, kind, {key: [factory()], "sigma_mm": "0.125"}, root=tmp_path)
    assert not path.exists()


def test_retired_stickers_do_not_coerce_stored_positions(tmp_path):
    payload = {"observations": [], "retired_stickers": [{**_marker(), "xyz": [1, True, 3], "class": "sticker"}]}
    with pytest.raises(ValueError, match=r"retired_stickers\[0\]\.xyz\[1\]"):
        store_payload(markers_path(tmp_path), MARKERS, payload, root=tmp_path)


@pytest.mark.parametrize("field,value", [
    ("xyz", (1, True, 3)), ("normal", (True, 0, 0)), ("face_xyz", (1, 2, np.bool_(True))),
    ("xyz_detect", (1, "2", 3)), ("sigma_mm", True), ("offset_n", True), ("use", 1),
])
def test_marker_constructor_checks_values_before_number_conversion(field, value):
    with pytest.raises(ValueError, match=rf"A/123\.{field}"):
        Observation("A", "123", **({"xyz": (1, 2, 3)} | {field: value}))


@pytest.mark.parametrize("field,value", [
    ("xyz", (1, True, 3)), ("covariance", ((True, 0., 0.), (0., 2., 0.), (0., 0., 3.))),
    ("sigma_mm", True), ("use", "false"),
])
def test_photo_constructor_checks_values_before_number_conversion(field, value):
    with pytest.raises(ValueError, match=rf"123\.{field}"):
        PhotoPoint("123", **({"xyz": (1, 2, 3)} | {field: value}))


@pytest.mark.parametrize(("new_set", "make_row", "list_field", "save"), [
    (MarkerSet, lambda xyz: Observation("A", "123", xyz), "observations", save_markers),
    (PhotoSet, lambda xyz: PhotoPoint("123", xyz), "points", save_photogrammetry),
])
def test_normal_observation_save_rechecks_original_fields(tmp_path, new_set, make_row, list_field, save):
    readings = new_set([make_row((np.int64(1), np.float32(2.5), 3))], sigma_mm=.125)
    path = save(tmp_path, readings)
    readings.sigma_mm = .25
    save(tmp_path, readings)
    old = path.read_bytes(), previous_record_path(path).read_bytes()
    readings.sigma_mm = "0.125"
    with pytest.raises(ValueError, match=r"\.sigma_mm: expected a number"):
        save(tmp_path, readings)
    assert (path.read_bytes(), previous_record_path(path).read_bytes()) == old
    readings.sigma_mm = .25
    object.__setattr__(getattr(readings, list_field)[0], "xyz", (1., True, 3.))
    with pytest.raises(ValueError, match=rf"{list_field}\[0\]\.xyz\[1\]"):
        save(tmp_path, readings)
    assert (path.read_bytes(), previous_record_path(path).read_bytes()) == old


@pytest.mark.parametrize("key", ["observations", "retired_stickers"])
@pytest.mark.parametrize("names", [("xyz", "xyz_mm"), ("xyz_mm", "xyz"),
                                   ("normal", "normal_xyz"), ("normal_xyz", "normal")])
def test_current_marker_reader_and_writer_refuse_ambiguous_coordinates(tmp_path, key, names):
    marker = {**_marker(), **({"class": "sticker"} if key == "retired_stickers" else {})}
    payload = {"observations": [], key: [marker]}
    path = store_payload(markers_path(tmp_path), MARKERS, payload, root=tmp_path, backup_previous=True)
    store_payload(path, MARKERS, {**payload, "sigma_mm": .125}, root=tmp_path, backup_previous=True)
    old = path.read_bytes(), previous_record_path(path).read_bytes()
    body = encode_payload(MARKERS, payload)
    current = body[key][0]
    for row in (marker, current):
        for name in names:
            row.pop(name, None)
        row[names[0]] = [1, 2, 3]
        row[names[1]] = [1, 2, 3]
    message = rf"{key}\[0\] contains both"
    with pytest.raises(ValueError, match=message):
        store_payload(path, MARKERS, payload, root=tmp_path, backup_previous=True)
    assert (path.read_bytes(), previous_record_path(path).read_bytes()) == old
    write_record(path, MARKERS, body, root=tmp_path)
    damaged = path.read_bytes(), previous_record_path(path).read_bytes()
    with pytest.raises(ValueError, match=message):
        load_markers(tmp_path)
    assert (path.read_bytes(), previous_record_path(path).read_bytes()) == damaged


def test_csv_imports_keep_string_identifiers_and_convert_numeric_cells(tmp_path):
    markers = MarkerSet(parse_markers_text("scan,marker,x,y,z,sigma_mm\nA,123,1,2.5,3,0.125"))
    photos = PhotoSet(parse_photogrammetry_text("name,x,y,z,sigma_mm\n123,1,2.5,3,0.125"))
    save_markers(tmp_path, markers)
    save_photogrammetry(tmp_path, photos)

    marker, = load_markers(tmp_path).observations
    photo, = load_photogrammetry(tmp_path).points
    assert marker.marker == photo.name == "123"
    assert marker.xyz == photo.xyz == (1., 2.5, 3.)
    assert marker.sigma_mm == photo.sigma_mm == .125


def test_invalid_photo_type_rolls_back_combined_observation_update(tmp_path):
    marker_path = store_payload(markers_path(tmp_path), MARKERS, {"observations": [_marker()]}, root=tmp_path)
    photo_path = store_payload(photogrammetry_path(tmp_path), PHOTOGRAMMETRY, {"points": [_photo()]}, root=tmp_path)
    old = marker_path.read_bytes(), photo_path.read_bytes()

    with pytest.raises(ValueError, match=r"points\[0\]\.xyz\[0\]"):
        with project_update(tmp_path, (marker_path, photo_path)):
            store_payload(marker_path, MARKERS, {"observations": [{**_marker(), "xyz": [99, 2.5, 3]}]}, root=tmp_path)
            store_payload(photo_path, PHOTOGRAMMETRY, {"points": [{**_photo(), "xyz": [True, 2.5, 3]}]}, root=tmp_path)

    assert (marker_path.read_bytes(), photo_path.read_bytes()) == old


@pytest.mark.parametrize("read", [
    lambda history: replay_observation_choice(history, ("cone", "A", "123", "")),
    lambda history: replay_probe_values(history, ["reading"]),
])
def test_register_history_refuses_malformed_starting_observations(read):
    seed = record_operation(PROJECT_SEED, values={"register": {MARKERS.name: {
        "observations": [{**_marker(), "marker": 123, "reading_id": "reading"}],
    }}})

    with pytest.raises(ValueError, match=r"observations\[0\]\.marker"):
        read(OperationHistory((seed,)))


@pytest.mark.parametrize("kind", [PROJECT_SEED, IMPORT_PHOTOGRAMMETRY, EDIT_PHOTOGRAMMETRY])
def test_photo_history_does_not_apply_malformed_observation(kind):
    valid = {"points": [_photo()]}
    malformed = {"points": [{**_photo(), "sigma_mm": "0.125"}]}
    seed = record_operation(PROJECT_SEED, values={"register": {PHOTOGRAMMETRY.name: valid}})
    if kind == PROJECT_SEED:
        invalid = record_operation(kind, values={"register": {PHOTOGRAMMETRY.name: malformed}})
        operations = (invalid,)
    elif kind == IMPORT_PHOTOGRAMMETRY:
        invalid = record_operation(kind, values={"points": malformed})
        operations = (seed, invalid)
    else:
        invalid = record_operation(kind, values={"changes": [{"target": "123", "after": malformed["points"][0]}]})
        operations = (seed, invalid)

    replayed = replay_photo_registration(OperationHistory(operations))

    assert replayed.state.table == (None if kind == PROJECT_SEED else valid)
    assert replayed.outcomes[-1].status is OperationStatus.UNAVAILABLE
    assert "points[0].sigma_mm: expected a number" in replayed.outcomes[-1].reason
