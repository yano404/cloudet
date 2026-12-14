"""Preserve the observation values and identity used by saved calculations."""

import json

import numpy as np
import pytest

from cloudet.data.files import file_digest
from cloudet.data.formats import PHOTOGRAMMETRY, store_payload
from cloudet.data.input_versions import input_versions, observation_version_changes
from cloudet.data.record_backups import backup_contents, converted_backup_path
from cloudet.data.records import format_backup_path, validate_record_document
from cloudet.data.registration_files import load_registration, registration_identity, transforms_path
from cloudet.data.solutions import check_solution, record_solution
from cloudet.migrate.project_formats import migrate_project


@pytest.fixture
def converted_photo(project_root):
    relative = "registration/photogrammetry.json"
    path = project_root / relative
    path.parent.mkdir()
    original = {"points": [{"name": "P1", "xyz": [3, 2, 1]}]}
    path.write_text(json.dumps(original), encoding="utf-8")
    versions = {relative: file_digest(path)}
    solution = record_solution("s0001", input_versions(project_root))
    migrate_project(project_root)
    return path, versions, solution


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


def test_transform_keeps_its_identity(project_root, converted_transform):
    _, expected = converted_transform
    assert registration_identity(project_root, load_registration(project_root)) == expected


def test_changed_transform_gets_new_identity(project_root, converted_transform):
    path, previous = converted_transform
    document = json.loads(path.read_bytes())
    document["body"]["transforms"]["scan"][0][3] = 10.0
    path.write_text(json.dumps(document), encoding="utf-8")
    assert registration_identity(project_root, load_registration(project_root)) != previous
