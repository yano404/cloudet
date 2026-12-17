"""Use the marker record's canonical outer version at current file boundaries."""

from dataclasses import replace

import pytest

from cloudet.data.files import content_digest, json_file_bytes, write_json_atomic
from cloudet.data.formats import MARKERS, load_payload, store_payload
from cloudet.data.input_versions import AdjustmentInputsUnavailable, InputSnapshot, input_versions, observation_version_changes
from cloudet.data.marker_types import MarkerSet, Observation
from cloudet.data.markers import load_markers, markers_path, save_markers
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.register.position_edits import edit_position
from cloudet.data.records import InvalidRecord, UnsupportedRecord, previous_record_path, read_record, record_document
from cloudet.register.observation_history import ObservationChoice, record_observation_choice, replay_observation_choice
from tests.support.project_records import save_operation_history


_WRONG_VERSIONS = (1, 2, 4, 3.0, True, "3", None)


@pytest.fixture
def recorded_markers(tmp_path):
    root = tmp_path
    values = MarkerSet([
        Observation("scan", "C1", (1.25, -2., 3.), sigma_mm=.125),
        Observation("scan", "S1", (4., 5., 6.), kind="sticker", normal=(0., 0., 1.),
                    face_xyz=(4., 5., 5.75), offset_mm=.25),
    ], sigma_mm=.05)
    path = save_markers(root, values)
    changed = MarkerSet(values.observations, sigma_mm=.08)
    save_markers(root, changed)
    return root, path, changed


def _stored_pair(path):
    previous = previous_record_path(path)
    return path.read_bytes(), previous.read_bytes() if previous.is_file() else None


@pytest.mark.parametrize("wrong", _WRONG_VERSIONS)
def test_current_marker_reader_and_input_versions_reject_wrong_duplicate_version(recorded_markers, wrong):
    root, path, values = recorded_markers
    document = read_record(path, MARKERS)
    document["body"]["observation_version"] = wrong
    write_json_atomic(path, document)
    before = _stored_pair(path)

    with pytest.raises(InvalidRecord, match="observation version"):
        load_markers(root)
    raw = input_versions(root)["markers"]
    assert "sha256" not in raw and "observation version" in raw["error"]
    snapshot = InputSnapshot(root, {path.resolve(): before[0]})
    with pytest.raises(InvalidRecord, match="observation version"):
        snapshot.observation_versions()
    with pytest.raises(InvalidRecord, match="observation version"):
        save_markers(root, values)
    assert _stored_pair(path) == before


@pytest.mark.parametrize("wrong", _WRONG_VERSIONS)
@pytest.mark.parametrize("field", ["version", "observation_version"])
def test_current_marker_writer_rejects_wrong_version_before_replacing_records(recorded_markers, wrong, field):
    root, path, _ = recorded_markers
    payload = load_payload(path, MARKERS)
    before = _stored_pair(path)

    with pytest.raises(InvalidRecord, match="observation version"):
        store_payload(path, MARKERS, {**payload, field: wrong}, root=root, backup_previous=True)

    assert _stored_pair(path) == before


@pytest.mark.parametrize("wrong", [*_WRONG_VERSIONS, "absent"])
def test_current_marker_reader_requires_the_outer_version_even_with_matching_inner_version(recorded_markers, wrong):
    root, path, _ = recorded_markers
    document = read_record(path, MARKERS)
    document["body"]["observation_version"] = MARKERS.version
    if wrong == "absent":
        del document["version"]
    else:
        document["version"] = wrong
    write_json_atomic(path, document)
    before = _stored_pair(path)

    with pytest.raises(UnsupportedRecord, match="unsupported version"):
        load_markers(root)
    raw = input_versions(root)["markers"]
    assert "sha256" not in raw and "unsupported version" in raw["error"]
    assert _stored_pair(path) == before


def test_matching_or_absent_duplicate_has_same_domain_and_semantic_fingerprint(recorded_markers):
    root, path, _ = recorded_markers
    document = read_record(path, MARKERS)
    version = document["body"]["observation_version"]
    assert type(version) is int and version == document["version"] == MARKERS.version
    original_domain = load_markers(root)
    before = path.read_bytes()
    prior = InputSnapshot(root, {path.resolve(): before})
    stored = prior.observation_versions()
    body = dict(document["body"])
    del body["observation_version"]
    without_duplicate = {**document, "body": body}
    write_json_atomic(path, without_duplicate)
    content = path.read_bytes()
    current = InputSnapshot(root, {path.resolve(): content})

    assert load_markers(root) == original_domain and current.observation_versions() == stored
    current.require_observations(stored)
    assert observation_version_changes(root, stored) == {}
    assert prior.versions()["markers"]["sha256"] == content_digest(before)
    assert current.versions()["markers"]["sha256"] == content_digest(content) != content_digest(before)
    with pytest.raises(AdjustmentInputsUnavailable, match="changed during the computation"):
        prior.require_current()
    assert path.read_bytes() == content and read_record(path, MARKERS)["body"] == body
    save_markers(root, original_domain)
    assert path.read_bytes() == content


def test_normal_marker_encoding_is_derived_and_preserves_history_replay(recorded_markers):
    root, path, _ = recorded_markers
    document = read_record(path, MARKERS)
    payload = load_payload(path, MARKERS)
    store_payload(path, MARKERS, {**payload, "observation_version": MARKERS.version}, root=root)
    rewritten = read_record(path, MARKERS)
    before = json_file_bytes({**document, "created": rewritten["created"]})
    assert path.read_bytes() == before
    assert rewritten["body"]["observation_version"] == rewritten["version"] == MARKERS.version
    assert load_payload(path, MARKERS) == payload

    edit_position(root, None, "West")
    history = read_operation_history(root)
    seed = history.operations[0]
    assert seed.values["register"][MARKERS.name] == payload
    assert "observation_version" not in seed.values["register"][MARKERS.name]
    cone = next(row for row in load_markers(root).observations if row.kind == "cone")
    keys = (("cone", cone.scan, cone.marker, cone.reading_id), ("sticker", "scan", "S1"))
    for key in keys:
        original = replay_observation_choice(history, key)
        assert original == ObservationChoice(True)
        wanted = replace(original, use=False, note="Measured again")
        steps = record_observation_choice(history, key, "use", original, wanted, source_version="recorded")
        history = history.appending(steps)
        assert replay_observation_choice(history, key) == wanted
    old = read_operation_history(root)
    save_operation_history(root, history, expected_version=old.history_version)
    assert read_operation_history(root).operations[0] == seed
    assert path.read_bytes() == before


@pytest.mark.parametrize("old_version", (1, 2))
def test_old_marker_versions_are_refused(tmp_path, old_version):
    root = tmp_path
    path = markers_path(root)
    values = {"version": old_version, "units": "mm", "observations": [
        {"scan": "scan", "marker": "S1", "class": "sticker", "xyz": [1.25, 2.5, 3.75]},
    ]}
    write_json_atomic(path, values)
    old = path.read_bytes()
    with pytest.raises(UnsupportedRecord, match="missing record header"):
        load_markers(root)
    assert path.read_bytes() == old
