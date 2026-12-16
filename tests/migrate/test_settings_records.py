"""Verify explicit settings conversion and saved input identity."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.data.calculation_values import calculation_payload_version
from cloudet.data.files import content_digest
from cloudet.data.formats import SETTINGS, TRANSFORMS
from cloudet.data.input_versions import input_versions, measurement_version_changes, record_input_fingerprint
from cloudet.data.pose_files import read_pose_snapshot
from cloudet.data.records import InvalidRecord, UnsupportedRecord, read_record
from cloudet.data.registration_files import covariance_path, load_registration, transforms_path
from cloudet.data.operations.settings_edits import save_settings_changes
from cloudet.data.settings import load_settings, with_registration_changes
from cloudet.data.solutions import SavedSolution, check_solution, load_solution_entry, save_solution
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.migrate.project_formats import migrate_project
from cloudet.migrate.record_conversion import conversion_adjustment_identity, load_conversion_payload
from tests.support.project_records import write_project_record


def test_requires_explicit_conversion(project_root):
    path = project_root / "settings.json"
    write_project_record(path, SETTINGS, {"detection": {
        "cylinder_shell_half_width_mm": 2, "cylinder_axial_half_length_mm": 30,
        "compute_backend": "cupy", "ransac_backend": "numpy",
    }})
    source = path.read_bytes()

    with pytest.raises(UnsupportedRecord, match="cloudet migrate"):
        load_settings(project_root)

    assert migrate_project(project_root, dry_run=True)
    assert path.read_bytes() == source
    migrate_project(project_root)
    assert load_settings(project_root).detection.ransac_backend == "seeded"
    assert load_settings(project_root).detection.compute_backend == "auto"
    migrated = path.read_bytes()
    assert not migrate_project(project_root)
    assert path.read_bytes() == migrated


@pytest.fixture
def former_inputs(project_root, measurement_record):
    path = project_root / "settings.json"
    payload = {"version": 1, "units": "mm", "registration": {"block_mm": 120.},
               "detection": {"compute_backend": "cupy"}, "rules": {"same_plane_mm": 4.}}
    write_project_record(path, SETTINGS, payload)
    source = path.read_bytes()
    inputs = input_versions(project_root)
    assert inputs["settings"]["sha256"] == record_input_fingerprint(source, "settings")
    run = SavedSolution("s0001", "2026-01-01", inputs, extra={"adjustment_id": "saved"})
    save_solution(project_root, run)
    measured = measurement_record([{
        "path": "settings.json", "digest": content_digest(source), "face_acquisition": True,
        "values": calculation_payload_version("settings.json", payload, measurement=True, acquisition=True),
    }])
    planned = migrate_project(project_root, dry_run=True)
    assert str(measured) in planned
    migrate_project(project_root)
    return load_solution_entry(project_root, run.id), read_record(measured, MEASURE_RESULTS)["inputs"]


def test_solution_compares_converted_values(project_root, former_inputs):
    run, _ = former_inputs
    assert not check_solution(project_root, run)[0]

    before = load_settings(project_root)
    after = replace(before, registration=replace(before.registration, icp_block_mm=140.0))
    save_settings_changes(project_root, before, after, sections=("registration",))

    assert check_solution(project_root, run)[0]


def test_measurement_accepts_converted_rules(project_root, former_inputs):
    _, provenance = former_inputs
    assert not measurement_version_changes(project_root, provenance)

    before = load_settings(project_root)
    after = replace(before, rules=replace(before.rules, pick_same_face_mm=2.0))
    save_settings_changes(project_root, before, after, sections=("rules",))

    assert measurement_version_changes(project_root, provenance) == {"settings.json": "changed"}


def test_conversion_preserves_saved_adjustment_origin_and_settings(project_root):
    path = transforms_path(project_root)
    origin = [100000.000000499, -1.000000501, -.0078125]
    rounded = [100000., -1.000001, -.007812]
    write_project_record(path, TRANSFORMS, {"origin": rounded, "transforms": {}, "params": {
        "block_mm": 120.0, "icp_block_mm": 80.0, "hold_sticker_sigma": True,
    }})
    covariance = covariance_path(project_root)
    np.savez(covariance, covariance=np.zeros((0, 0)), origin=origin, scan_ids=[], scan_columns=np.array([], dtype=int))
    old_archive = covariance.read_bytes()
    original = content_digest(path.read_bytes())

    with pytest.raises(UnsupportedRecord, match="cloudet migrate"):
        load_registration(project_root)

    migrate_project(project_root)
    result = load_conversion_payload(path, TRANSFORMS)
    assert conversion_adjustment_identity(path) == original
    assert result["origin"] == rounded
    with pytest.raises(InvalidRecord, match="adjustment ID"):
        read_pose_snapshot(project_root)
    assert covariance.read_bytes() == old_archive
    with np.load(covariance, allow_pickle=False) as archive:
        assert np.array_equal(archive["origin"], origin)
    params = with_registration_changes(load_settings(project_root).registration, result["params"])
    assert (params.icp_block_mm, params.face_gap_block_mm) == (80.0, 120.0)
    assert not params.hold_sticker_normal
