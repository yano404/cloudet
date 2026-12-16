"""Verify that published adjustments can be used without losing a prior solution."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import track_publications
from cloudet.data.formats import SOLUTION, TRANSFORMS
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.pose_files import read_pose_snapshot
from cloudet.data.records import InvalidRecord, read_record, record_input
from cloudet.data.registration_files import load_registration, previous_dir, transforms_path
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.settings import RegistrationParams
from cloudet.data.solutions import solutions_dir
from cloudet.register import registration_serialization
from cloudet.register.photo_matching import match_project
from cloudet.register.photo_share import load_perfect_photogrammetry_pose
from cloudet.register.registration_serialization import prepare_registration, save_registration
from cloudet.register.results import adjust_project
from cloudet.register.solution_commands import keep_solution
from tests.support.photo_network_testbed import PHOTO_SETTINGS, write_photo_network


def _mixed_observations(root, ratio, seed):
    save_scans(root, ScanSet([Scan("a", "a.ply", fixed=True), Scan("b", "b.ply"), Scan("c", "c.ply")]))
    rng = np.random.default_rng(seed)
    observations = []
    for index, world in enumerate(rng.uniform(-200., 200., size=(16, 3))):
        for scan in ("a", "b"):
            point = world + rng.normal(0., 0.1, size=3)
            observations.append(Observation(scan, f"C{index}", tuple(point), sigma_mm=0.1))
    normal = np.array([0., 0., 1.])
    for index, world in enumerate(rng.uniform(-200., 200., size=(16, 3))):
        for scan in ("b", "c"):
            point = world + rng.normal(0., 0.1 / ratio, size=3)
            observations.append(Observation(scan, f"ST{index}", tuple(point), kind="sticker", normal=tuple(normal),
                                            face_xyz=tuple(point - 0.3 * normal), offset_mm=0.3,
                                            offset_sigma_mm=0.001, offset_n=25))
    save_markers(root, MarkerSet(observations))
    return RegistrationParams(use_edges=False, use_photogrammetry=False, variance_components=True,
                              sticker_sigma_normal_mm=1e-5, sticker_sigma_tangent_mm=1e-5)


def _project_files(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("ratio", [1_000_000, 3_000_000])
@pytest.mark.parametrize("seed", [0, 1])
def test_indefinite_adjustment_keeps_active_and_previous(tmp_path, ratio, seed):
    params = _mixed_observations(tmp_path, ratio, seed)
    normal = replace(params, variance_components=False)
    adjust_project(tmp_path, normal)
    first = read_pose_snapshot(tmp_path)
    adjust_project(tmp_path, normal)
    active = read_pose_snapshot(tmp_path)
    assert active.registration["adjustment_id"] != first.registration["adjustment_id"]
    assert previous_dir(tmp_path).is_dir()
    before = _project_files(tmp_path)

    publications = []
    with track_publications(lambda _src, target: publications.append(target)):
        with pytest.raises(CalculationRefused, match="covariance is not positive semidefinite"):
            adjust_project(tmp_path, params)

    assert publications == []
    assert _project_files(tmp_path) == before
    assert read_pose_snapshot(tmp_path).matches(active.registration)


@pytest.mark.parametrize("named", [False, True])
def test_indefinite_adjustment_cannot_be_kept_or_saved_directly(tmp_path, named):
    params = _mixed_observations(tmp_path, 1_000_000, 0)
    adjust_project(tmp_path, replace(params, variance_components=False))
    result = adjust_project(tmp_path, params, save=False)
    assert result.adjustment.converged
    before = _project_files(tmp_path)
    publications = []
    with track_publications(lambda _src, target: publications.append(target)):
        with pytest.raises(CalculationRefused, match="covariance is not positive semidefinite"):
            if named:
                keep_solution(tmp_path, result, result.snapshot.versions(), name="Boundary")
            else:
                save_registration(tmp_path, result)

    assert publications == []
    assert _project_files(tmp_path) == before


def test_indefinite_first_adjustment_publishes_nothing(tmp_path):
    params = _mixed_observations(tmp_path, 1_000_000, 0)
    before = _project_files(tmp_path)
    publications = []
    with track_publications(lambda _src, target: publications.append(target)):
        with pytest.raises(CalculationRefused, match="covariance is not positive semidefinite"):
            adjust_project(tmp_path, params)
    assert publications == []
    assert _project_files(tmp_path) == before


def test_valid_named_adjustment_and_nonconverged_diagnostic(tmp_path):
    params = _mixed_observations(tmp_path, 1_000_000, 0)
    valid = adjust_project(tmp_path, replace(params, variance_components=False))
    active = read_pose_snapshot(tmp_path)
    kept, name_failure = keep_solution(tmp_path, valid, valid.snapshot.versions(), name="Reference")
    assert name_failure == ""
    named = read_pose_snapshot(tmp_path, kept.id)
    assert named.registration["adjustment_id"] == kept.extra["adjustment_id"]
    np.testing.assert_array_equal(named.pose.covariance, active.pose.covariance)
    transforms = read_record(transforms_path(tmp_path, kept.id), TRANSFORMS)
    solution = read_record(solutions_dir(tmp_path) / f"{kept.id}.json", SOLUTION)
    assert transforms["inputs"] == solution["inputs"]
    assert transforms["inputs"][:-1] == list(valid.inputs)
    history = read_operation_history(tmp_path)
    history_path = operation_history_path(tmp_path)
    expected = record_input("operations", history_path.name, history_path.read_bytes())
    assert transforms["inputs"][-1] == {**expected, "history_version": history.history_version,
                                        "operation": history.operations[-1].identity}

    path = save_registration(tmp_path, valid, name="comparison")
    assert path == transforms_path(tmp_path, "comparison")
    assert read_record(path, TRANSFORMS)["inputs"] == list(valid.inputs)
    np.testing.assert_array_equal(read_pose_snapshot(tmp_path, "comparison").pose.covariance, active.pose.covariance)
    assert read_pose_snapshot(tmp_path).matches(active.registration)

    result = adjust_project(tmp_path, params, save=False)
    diagnostic = replace(result, adjustment=replace(result.adjustment, converged=False))
    kept, name_failure = keep_solution(tmp_path, diagnostic, diagnostic.snapshot.versions(), name="Diagnostic")
    assert name_failure == ""
    assert load_registration(tmp_path, kept.id)["converged"] is False
    with pytest.raises(CalculationRefused, match="did not converge"):
        read_pose_snapshot(tmp_path, kept.id)
    assert read_pose_snapshot(tmp_path).matches(active.registration)


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("converged", [False, True])
def test_invalid_provenance_cannot_change_the_project(tmp_path, named, converged):
    params = replace(_mixed_observations(tmp_path, 1_000_000, 0), variance_components=False)
    adjust_project(tmp_path, params)
    result = adjust_project(tmp_path, params)
    kept, _ = keep_solution(tmp_path, result, result.snapshot.versions(), name="Before")
    assert kept.id and previous_dir(tmp_path).is_dir()
    active = read_pose_snapshot(tmp_path)
    before = _project_files(tmp_path)
    malformed = {"role": "extra", "path": "scans.json", "algorithm": "sha256"}
    invalid = replace(result, inputs=(*result.inputs, malformed),
                      adjustment=replace(result.adjustment, converged=converged))

    publications = []
    with track_publications(lambda _src, target: publications.append(target)):
        with pytest.raises(InvalidRecord, match="invalid input provenance"):
            if named:
                keep_solution(tmp_path, invalid, invalid.snapshot.versions(), name="Rejected")
            else:
                save_registration(tmp_path, invalid)
    assert publications == []
    assert _project_files(tmp_path) == before
    assert read_pose_snapshot(tmp_path).matches(active.registration)


@pytest.mark.parametrize("operation_error", ["missing digest", "not JSON"])
def test_final_receipt_is_validated_before_replacing_covariance(tmp_path, operation_error):
    params = replace(_mixed_observations(tmp_path, 1_000_000, 0), variance_components=False)
    result = adjust_project(tmp_path, params)
    prepared = prepare_registration(tmp_path, result)
    before = _project_files(tmp_path)
    invalid_receipt = {"role": "operations", "path": "operations.json", "algorithm": "sha256"}
    error = InvalidRecord
    if operation_error == "not JSON":
        invalid_receipt = {**record_input("operations", "operations.json", b"test"), "extra": object()}
        error = TypeError

    publications = []
    with track_publications(lambda _src, target: publications.append(target)):
        with pytest.raises(error):
            prepared.for_solution("alternate", invalid_receipt).publish()
    assert publications == []
    assert _project_files(tmp_path) == before


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("invalid_field", ["non-JSON provenance", "nonfinite diagnostic"])
def test_unsavable_registration_cannot_change_the_project(tmp_path, named, invalid_field):
    params = replace(_mixed_observations(tmp_path, 1_000_000, 0), variance_components=False)
    adjust_project(tmp_path, params)
    valid = adjust_project(tmp_path, params)
    keep_solution(tmp_path, valid, valid.snapshot.versions(), name="Before")
    active = read_pose_snapshot(tmp_path)
    before = _project_files(tmp_path)

    if invalid_field == "non-JSON provenance":
        receipt = {**record_input("marker", "registration/markers.json", b"example"), "extra": object()}
        invalid = replace(valid, inputs=(*valid.inputs, receipt))
        error, message = TypeError, "is not JSON serializable"
    else:
        invalid = replace(valid, adjustment=replace(valid.adjustment, converged=False, sigma0_sq=float("inf")))
        error, message = ValueError, "sigma0_sq: expected a finite value"
    publications = []
    with track_publications(lambda _src, target: publications.append(target)):
        with pytest.raises(error, match=message):
            if named:
                keep_solution(tmp_path, invalid, invalid.snapshot.versions(), name="Unreadable")
            else:
                save_registration(tmp_path, invalid)

    assert publications == []
    assert _project_files(tmp_path) == before
    assert read_pose_snapshot(tmp_path).matches(active.registration)


@pytest.fixture
def fitted_photo_result(tmp_path):
    root, _ = write_photo_network(tmp_path)
    adjust_project(root, PHOTO_SETTINGS)
    match_project(root, PHOTO_SETTINGS)
    return root, adjust_project(root, PHOTO_SETTINGS)


@pytest.mark.parametrize("field,message", [
    ("photo_names", "invalid photogrammetry point names"),
    ("photo_cross", "invalid photogrammetry covariance"),
    ("photo_covariance", "photogrammetry point covariance: covariance is not positive semidefinite"),
])
def test_primary_photo_arrays_must_be_readable(fitted_photo_result, field, message):
    root, result = fitted_photo_result
    adjustment = result.adjustment
    if field == "photo_names":
        value = (adjustment.photo_names[0],) * len(adjustment.photo_names)
    elif field == "photo_cross":
        value = adjustment.photo_cross[:, 1:]
    else:
        value = np.eye(len(adjustment.photo_covariance))
        value[0, 1] = value[1, 0] = 2
    assert adjustment.converged and adjustment.photo_cross.size
    broken = replace(result, adjustment=replace(adjustment, **{field: value}))
    before = _project_files(root)
    publications = []
    with track_publications(lambda _src, target: publications.append(target)):
        with pytest.raises(CalculationRefused, match=message):
            save_registration(root, broken)
    assert publications == []
    assert _project_files(root) == before


def test_optional_photo_covariance_keeps_its_own_diagnostic(fitted_photo_result, monkeypatch):
    root, result = fitted_photo_result
    invalid = np.eye(len(result.adjustment.covariance))
    invalid[0, 1] = invalid[1, 0] = 2
    monkeypatch.setattr(registration_serialization, "perfect_photogrammetry_covariance", lambda _adjustment: invalid)

    save_registration(root, result)
    snapshot = read_pose_snapshot(root)
    assert snapshot.photo_names == result.adjustment.photo_names
    assert snapshot.photo_cross.shape == result.adjustment.photo_cross.shape
    perfect, diagnostic = load_perfect_photogrammetry_pose(root, snapshot)
    assert perfect is None
    assert "covariance is not positive semidefinite" in diagnostic
