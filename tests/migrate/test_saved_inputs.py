"""Preserve the observation values and identity used by saved calculations."""

import json

import numpy as np
import pytest

from cloudet.data.files import file_digest
from cloudet.data.formats import MARKERS, PHOTOGRAMMETRY, REFERENCES, SCANS, store_payload
from cloudet.data.input_versions import input_versions, observation_version_changes
from cloudet.data.record_backups import backup_contents, converted_backup_path
from cloudet.data.markers import load_markers, markers_path
from cloudet.data.records import InvalidRecord, UnsupportedRecord, conversion_backup_path, format_backup_path, validate_record_document
from cloudet.data.references import load_references, references_path
from cloudet.data.registration_files import load_registration, transforms_path
from cloudet.data.scans import legacy_position_id, load_scans, scans_path
from cloudet.data.solutions import check_solution, load_solution_entry, record_solution, save_solution
from cloudet.migrate.project_formats import migrate_project
from cloudet.migrate.record_conversion import conversion_adjustment_identity
from tests.support.project_records import write_project_record


@pytest.fixture
def converted_photo(project_root):
    relative = "registration/photogrammetry.json"
    path = project_root / relative
    path.parent.mkdir()
    original = {"points": [{"name": "P1", "xyz": [3, 2, 1]}]}
    path.write_text(json.dumps(original), encoding="utf-8")
    versions = input_versions(project_root)
    versions["photogrammetry"] = {"path": relative, "sha256": file_digest(path)}
    solution = record_solution("s0001", versions, adjustment_id="saved")
    saved = save_solution(project_root, solution)
    original_solution = saved.read_bytes()
    with pytest.raises(UnsupportedRecord, match="cloudet migrate"):
        load_solution_entry(project_root, solution.id)
    assert saved.read_bytes() == original_solution
    migrate_project(project_root)
    converted = load_solution_entry(project_root, solution.id)
    assert not converted.inputs
    assert conversion_backup_path(saved, original_solution).read_bytes() == original_solution
    return path, {relative: converted.extra["observation_versions"][relative]}, converted


def test_wrapped_photo_has_same_version(project_root, converted_photo):
    _, versions, _ = converted_photo
    assert observation_version_changes(project_root, versions) == {}


def test_photo_edit_changes_version(project_root, converted_photo):
    path, versions, _ = converted_photo
    store_payload(path, PHOTOGRAMMETRY, {"points": [{"name": "P1", "xyz": [3, 2, 4]}]})
    assert observation_version_changes(project_root, versions) == {next(iter(versions)): "changed"}


def test_photo_remains_current(project_root, converted_photo):
    _, _, solution = converted_photo
    _, inputs = check_solution(project_root, solution)
    assert next(entry.status for entry in inputs if entry.input == "photogrammetry") == "same"


def test_archive_uses_current_envelope(converted_photo):
    path, _, _ = converted_photo
    backup = format_backup_path(path, 1)
    archive = backup_contents(backup, PHOTOGRAMMETRY)
    document = validate_record_document(PHOTOGRAMMETRY, archive, backup)
    assert document["inputs"][0]["digest"] == file_digest(backup)


def test_converts_preexisting_backup(project_root, converted_photo):
    path, _, _ = converted_photo
    backup = format_backup_path(path, 1)
    archive = converted_backup_path(backup)
    archive.unlink()
    assert migrate_project(project_root) == [str(archive.resolve())]


def test_archive_requires_matching_original(converted_photo):
    path, _, _ = converted_photo
    backup = format_backup_path(path, 1)
    edited = b'{"points": []}'
    backup.write_bytes(edited)
    assert backup_contents(backup, PHOTOGRAMMETRY) == edited


@pytest.fixture
def converted_transform(project_root):
    path = transforms_path(project_root)
    path.parent.mkdir()
    original = {"transforms": {"scan": np.eye(4).tolist()}}
    path.write_text(json.dumps(original), encoding="utf-8")
    identity = file_digest(path)
    migrate_project(project_root)
    return path, identity


def test_conversion_preserves_the_transform_origin_without_assigning_an_id(project_root, converted_transform):
    path, expected = converted_transform
    assert conversion_adjustment_identity(path) == expected
    with pytest.raises(InvalidRecord, match="adjustment ID"):
        load_registration(project_root)


def test_conversion_does_not_reuse_the_origin_of_a_changed_transform(project_root, converted_transform):
    path, previous = converted_transform
    document = json.loads(path.read_bytes())
    document["body"]["transforms"]["scan"][0][3] = 10.0
    path.write_text(json.dumps(document), encoding="utf-8")
    assert conversion_adjustment_identity(path) != previous
    with pytest.raises(InvalidRecord, match="adjustment ID"):
        load_registration(project_root)


def test_position_can_be_found_from_history(project_root):
    position = legacy_position_id("Stand")
    store_payload(scans_path(project_root), SCANS, {"scans": [{"id": "scan", "cloud": "scan.ply"}]})
    store_payload(references_path(project_root), REFERENCES, {
        "points": [{"name": "Cone", "observations": [{"scan": "scan", "xyz": [1, 2, 3], "position_id": position}]}],
        "edits": [{"before": {"position": "Stand"}}],
    })

    migrate_project(project_root)

    assert load_scans(project_root).position_name(position) == "Stand"
    assert load_references(project_root).point("Cone").observations[0].position_id == position


@pytest.fixture
def earlier_sticker(project_root):
    return write_project_record(markers_path(project_root), MARKERS, {"version": 2, "observations": [
        {"scan": "scan", "marker": "S1", "xyz": [1, 2, 3], "class": "sticker"},
    ]})


def test_rejects_old_observation_version(project_root, earlier_sticker):
    with pytest.raises(UnsupportedRecord, match="cloudet migrate"):
        load_markers(project_root)


def test_conversion_keeps_sticker(project_root, earlier_sticker):
    migrate_project(project_root)
    sticker, = load_markers(project_root).observations
    assert sticker.xyz == (1, 2, 3)
    assert not sticker.use
