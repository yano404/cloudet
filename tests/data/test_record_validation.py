"""Malformed inputs fail at their read boundary."""


import json
import re
import numpy as np
import pytest

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.covariance_numerics import require_positive_covariance
from cloudet.core.plane_uncertainty import delta_from_gaps
from cloudet.core.plyio import read_ply_xyz
from cloudet.core.pose_uncertainty import PoseCovariance, PoseStatus, point_covariance
from cloudet.data.formats import SCANS, SETTINGS, TRANSFORMS, store_payload, EDGES, load_payload
from cloudet.data.pose_files import centre_sigmas, read_pose_snapshot, validate_covariance
from cloudet.data.references import References, load_references, save_references
from cloudet.data.registration_files import load_registration, transforms_path, covariance_path, edges_dir, perfect_photogrammetry_path
from cloudet.data.scans import load_scans
from cloudet.data.settings import CloudetSettings, RegistrationParams, load_settings, save_settings
from cloudet.register.photo_share import load_perfect_photogrammetry_pose
from tests.support.project_records import write_project_record


@pytest.mark.parametrize("fields, message", [
    ({"fixed": "false"}, "fixed: expected true or false"),
    ({"position_id": "absent"}, "unknown position"),
])
def test_scan_rejects_invalid_field(tmp_path, fields, message):
    scan = {"id": "scan", "cloud": "scan.ply", **fields}
    write_project_record(tmp_path / "scans.json", SCANS, {"scans": [scan]})
    with pytest.raises(ValueError, match=message):
        load_scans(tmp_path)


def test_cone_position_needs_known_reference(tmp_path):
    """Reference position links require a matching catalogue entry."""
    references = References()
    references.set_observation("point", "scan", (1, 2, 3), position_id="absent")
    save_references(tmp_path, references)
    with pytest.raises(ValueError, match="observations name unknown positions"):
        load_references(tmp_path)


def test_rejects_inverse_coordinates(tmp_path):
    """Rejects the inverse coordinate convention."""
    path = transforms_path(tmp_path)
    store_payload(path, TRANSFORMS, {"adjustment_id": "saved", "transforms": {"scan": np.eye(4).tolist()}}, root=tmp_path)
    doc = json.loads(path.read_text())
    doc["body"]["coordinate_convention"] = "registration_to_scan_export"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="unsupported coordinate convention"):
        load_registration(tmp_path)


def test_transforms_need_coordinate_rule(tmp_path):
    """Current transforms require a coordinate convention."""
    path = transforms_path(tmp_path)
    store_payload(path, TRANSFORMS, {"adjustment_id": "saved", "transforms": {"scan": np.eye(4).tolist()}}, root=tmp_path)
    document = json.loads(path.read_text())
    del document["body"]["coordinate_convention"]
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="unsupported coordinate convention"):
        load_registration(tmp_path)


def test_rejects_data_before_vertices(tmp_path):
    cloud = tmp_path / "cloud.ply"
    cloud.write_text("ply\nformat ascii 1.0\nelement face 1\nproperty float a\n"
                     "element vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
                     "0\n1 2 3\n")
    with pytest.raises(ValueError, match="before any other elements"):
        read_ply_xyz(cloud)


def test_rejects_non_finite_vertices(tmp_path):
    cloud = tmp_path / "cloud.ply"
    cloud.write_text("ply\nformat ascii 1.0\nelement vertex 1\n"
                     "property float x\nproperty float y\nproperty float z\nend_header\n1 inf 3\n")
    with pytest.raises(ValueError, match="non-finite coordinate"):
        read_ply_xyz(cloud)


def test_missing_covariance_is_not_fixed():
    """Missing covariance is not a fixed pose."""
    transforms = {scan: np.eye(4) for scan in ("fixed", "estimated", "absent")}
    pose = PoseCovariance(np.eye(6), np.zeros(3), {"estimated": 0}, transforms, frozenset({"fixed"}))
    assert [pose.status(scan) for scan in transforms] == [PoseStatus.FIXED, PoseStatus.ESTIMATED, PoseStatus.ABSENT]


def test_covariance_columns_match_scan_ids(tmp_path):
    """Covariance columns must match the scan ids."""
    store_payload(transforms_path(tmp_path), TRANSFORMS, {"adjustment_id": "saved", "transforms": {"scan": np.eye(4).tolist()}}, root=tmp_path)
    np.savez(covariance_path(tmp_path), adjustment_id="saved", covariance=np.eye(6), origin=np.zeros(3),
             scan_ids=np.array(["scan"]), scan_columns=np.empty(0, dtype=np.int64))
    with pytest.raises(ValueError, match="invalid scan columns"):
        read_pose_snapshot(tmp_path)


@pytest.mark.parametrize("offset", [0.00000075, .5, 1.5])
def test_equal_adjustment_id_does_not_hide_an_origin_mismatch(tmp_path, offset):
    origin = [100000., 0., 0.]
    store_payload(transforms_path(tmp_path), TRANSFORMS, {
        "adjustment_id": "same-id", "transforms": {"scan": np.eye(4).tolist()},
        "scans": {"scan": {"center": [100001., 0., 0.]}}, "origin": origin,
    }, root=tmp_path)
    archive = {"adjustment_id": "same-id", "covariance": np.diag([0., 0., 1e-4, 1e-6, 1e-6, 1e-6]),
               "scan_ids": ["scan"], "scan_columns": [0]}
    covariance = covariance_path(tmp_path)
    perfect_file = perfect_photogrammetry_path(tmp_path)
    np.savez(covariance, **archive, origin=origin)
    np.savez(perfect_file, **archive, origin=origin)
    snapshot = read_pose_snapshot(tmp_path)
    assert centre_sigmas(snapshot)["scan"] == pytest.approx(np.sqrt(1.01e-4))
    perfect_pose, message = load_perfect_photogrammetry_pose(tmp_path, snapshot)
    assert perfect_pose is not None and message == ""

    np.savez(perfect_file, **archive, origin=[origin[0] + offset, 0., 0.])
    perfect_pose, message = load_perfect_photogrammetry_pose(tmp_path, snapshot)
    assert perfect_pose is None and "origins differ" in message

    np.savez(covariance, **archive, origin=[origin[0] + offset, 0., 0.])
    with pytest.raises(ValueError, match="origins differ"):
        read_pose_snapshot(tmp_path)


def test_missing_json_origin_uses_full_archive_origin(tmp_path):
    store_payload(transforms_path(tmp_path), TRANSFORMS, {"adjustment_id": "saved", "transforms": {"scan": np.eye(4).tolist()}}, root=tmp_path)
    origin = [100000.50000049, -123.12345651, .00000049]
    np.savez(covariance_path(tmp_path), adjustment_id="saved", covariance=np.eye(6), origin=origin, scan_ids=["scan"], scan_columns=[0])
    assert np.array_equal(read_pose_snapshot(tmp_path).pose.origin, origin)


@pytest.mark.parametrize("origin_y", [1e-7, 1e-6])
def test_saved_centre_preserves_correlated_pose_cancellation(tmp_path, origin_y):
    centre = np.array([0., 2000., 0.])
    origin = np.array([0., origin_y, 0.])
    transform = np.eye(4).tolist()
    store_payload(transforms_path(tmp_path), TRANSFORMS, {
        "adjustment_id": "cancellation", "transforms": {"scan": transform, "fixed": transform},
        "scans": {"scan": {"center": centre.tolist(), "fixed": False},
                  "fixed": {"center": centre.tolist(), "fixed": True}},
        "origin": np.round(origin, 6).tolist(),
    }, root=tmp_path)
    shared_error = np.array([0., 0., 1., 2000., 0., 0.]) * 2.**-15
    covariance = np.outer(shared_error, shared_error) + np.diag([2.**-100, 2.**-100, 0., 0., 2.**-80, 2.**-80])
    np.savez(covariance_path(tmp_path), adjustment_id="cancellation", covariance=covariance,
             origin=origin, scan_ids=["scan"], scan_columns=[0])
    snapshot = read_pose_snapshot(tmp_path)

    # The represented lever arm multiplies the shared rotation error, which
    # almost exactly cancels its contribution to x translation.
    x_variance = ((centre[1] - origin[1]) - centre[1]) ** 2 * 2.**-30
    actual = point_covariance(snapshot.pose.covariance, centre, origin)
    assert actual[0, 0] == pytest.approx(x_variance, rel=1e-14, abs=0)
    assert centre_sigmas(snapshot) == {"scan": pytest.approx(np.sqrt(x_variance), rel=1e-14, abs=0)}


def test_point_covariance_averages_roundoff_asymmetry():
    covariance = np.diag([1., 1., 1., 4., 9., 1.])
    covariance[3, 4] = .25 - 2.**-27
    covariance[4, 3] = .25 + 2.**-27
    expected = [[4., .25, 0.], [.25, 9., 0.], [0., 0., 1.]]
    np.testing.assert_array_equal(point_covariance(covariance, np.zeros(3), np.zeros(3)), expected)


def test_subnormal_pose_variances_survive_saved_validation_and_propagation():
    smallest = np.nextafter(0., 1.)
    covariance = np.eye(6) * smallest
    at_origin = np.zeros(3)

    saved = validate_covariance(covariance, "saved covariance")

    np.testing.assert_array_equal(saved, covariance)
    for twist in (covariance, saved):
        np.testing.assert_array_equal(point_covariance(twist, at_origin, at_origin), np.eye(3) * smallest)


def test_coincident_surfaces_have_zero_error():
    """Exact coincident faces have zero surface variance."""
    assert delta_from_gaps([0, 0], [0, 0]) == (0, 0)



def test_mixed_gap_variances_stay_finite():

    variance, sigma = delta_from_gaps([np.sqrt(2), 0, 0, 0, 0, 0], [0, 2, 2, 2, 2, 2])
    assert 0 < variance < 1
    assert 0 < sigma < float("inf")


def test_covariance_requires_psd():
    """Covariance must be positive semidefinite."""
    with pytest.raises(ValueError, match="not positive semidefinite"):
        validate_covariance(np.array([[1.0, 2.0], [2.0, 1.0]]), "test covariance")


@pytest.mark.parametrize(("values", "saved_error", "calculated_error"), [
    ([[1, .25], [.25, 1]], None, None),
    ([[1, 1], [1, 1]], None, None),
    ([[-1, 0], [0, 1]], "negative covariance variance", "expected nonnegative variances"),
    ([[0, 0], [.25, 1]], "nonzero covariance for a zero-variance parameter", "nonzero covariance for a zero variance"),
    ([[1, np.nextafter(1., 2.)], [np.nextafter(1., 2.), 1]], None, None),
    ([[1, 1 + 2e-15], [1 + 2e-15, 1]], "covariance is not positive semidefinite", "expected a positive semidefinite covariance"),
    ([[1, .25 + 1e-10], [.25, 1]], None, "expected a symmetric covariance"),
    ([[1, .25 + 1e-5], [.25, 1]], "expected a symmetric covariance matrix", "expected a symmetric covariance"),
    ([[1, 1.5], [.25, 1]], "expected a symmetric covariance matrix", "expected a positive semidefinite covariance"),
    ([[1, -.75, -.75], [-.75, 1, -.75], [-.75, -.75, 1]],
     "covariance is not positive semidefinite", "expected a positive semidefinite covariance"),
], ids=["symmetric", "singular", "negative-variance", "zero-variance-column", "correlation-roundoff",
        "correlation-bound", "small-asymmetry", "large-asymmetry", "bound-before-symmetry", "jointly-indefinite"])
@pytest.mark.parametrize("mixed_units", [False, True], ids=["same-units", "mixed-units"])
def test_saved_and_calculated_covariance_checks(values, saved_error, calculated_error, mixed_units):
    covariance = np.array(values, dtype=float)
    if mixed_units:
        scales = np.array([2. ** 200, 2. ** -200, 1.])[:len(covariance)]
        covariance = covariance * scales[:, None] * scales[None, :]

    if saved_error:
        with pytest.raises(CalculationRefused, match=f"^test: {re.escape(saved_error)}$") as refused:
            validate_covariance(covariance, "test")
        if saved_error == "covariance is not positive semidefinite":
            assert isinstance(refused.value.__cause__, np.linalg.LinAlgError)
    else:
        result = validate_covariance(covariance, "test")
        np.testing.assert_array_equal(result, .5 * covariance + .5 * covariance.T)

    if calculated_error:
        with pytest.raises(CalculationRefused, match=f"^test: {re.escape(calculated_error)}$"):
            require_positive_covariance(covariance, "test")
    else:
        require_positive_covariance(covariance, "test")


@pytest.mark.parametrize("covariance", [np.zeros((0, 0)), np.zeros((2, 2), dtype=np.int16),
                                        np.array([[-0., 0.], [-0., -0.]], dtype=np.float32)])
def test_zero_covariance_retains_saved_input(covariance):
    assert validate_covariance(covariance, "test") is covariance
    require_positive_covariance(covariance, "test")


@pytest.fixture
def asymmetric_covariance_archive(tmp_path):

    store_payload(transforms_path(tmp_path), TRANSFORMS, {"adjustment_id": "saved", "transforms": {"scan": np.eye(4).tolist()}}, root=tmp_path)

    def write(asymmetry):
        covariance = np.eye(6)
        covariance[0, 1] = asymmetry
        np.savez(covariance_path(tmp_path), adjustment_id="saved", covariance=covariance, origin=np.zeros(3),
                 scan_ids=np.array(["scan"]), scan_columns=np.zeros(1, dtype=int))
        return tmp_path

    return write


def test_covariance_roundoff_is_symmetrized(asymmetric_covariance_archive):

    root = asymmetric_covariance_archive(1.67e-9)
    covariance = read_pose_snapshot(root).pose.covariance
    assert covariance[0, 1] == covariance[1, 0] == 1.67e-9 / 2


def test_asymmetric_covariance_is_refused(asymmetric_covariance_archive):
    """Covariance larger asymmetry is refused."""
    root = asymmetric_covariance_archive(1e-3)
    with pytest.raises(ValueError, match="expected a symmetric covariance matrix"):
        read_pose_snapshot(root)


def test_columns_cannot_join_positions(tmp_path):
    """Covariance columns cannot join distinct positions."""
    store_payload(transforms_path(tmp_path), TRANSFORMS,
                  {"adjustment_id": "saved", "transforms": {"scan_a": np.eye(4).tolist(), "scan_b": np.eye(4).tolist()}}, root=tmp_path)
    np.savez(covariance_path(tmp_path), adjustment_id="saved", covariance=np.eye(6), origin=np.zeros(3),
             scan_ids=np.array(["scan_a", "scan_b"]), scan_columns=np.zeros(2, dtype=int))
    with pytest.raises(ValueError, match="different device positions share covariance columns"):
        read_pose_snapshot(tmp_path)


@pytest.mark.parametrize(("rotation_scale", "last_row_w"), ((2., 1.), (1.000003, 1.), (.999997, 1.),
                                                           (1., 1.000003), (1., .999997)),
                         ids=("doubled", "expanded", "shrunk", "last-row-expanded", "last-row-shrunk"))
def test_refuses_bad_rigid_transform(tmp_path, rotation_scale, last_row_w):
    path = transforms_path(tmp_path)
    saved = {"adjustment_id": "saved", "scans": {"scan": {"fixed": True}},
             "transforms": {"scan": np.eye(4).tolist()}}
    store_payload(path, TRANSFORMS, saved, root=tmp_path)
    np.savez(covariance_path(tmp_path), adjustment_id="saved", covariance=np.zeros((0, 0)), origin=np.zeros(3),
             scan_ids=np.array([], dtype=str), scan_columns=np.array([], dtype=int))
    assert read_pose_snapshot(tmp_path).registration["adjustment_id"] == "saved"
    previous = path.read_bytes(), covariance_path(tmp_path).read_bytes()
    matrix = np.diag([rotation_scale, rotation_scale, rotation_scale, last_row_w])
    invalid = {**saved, "transforms": {"scan": matrix.tolist()}}

    with pytest.raises(ValueError, match="proper rigid transform"):
        store_payload(path, TRANSFORMS, invalid, root=tmp_path)
    assert (path.read_bytes(), covariance_path(tmp_path).read_bytes()) == previous

    write_project_record(path, TRANSFORMS, invalid)
    corrupted = path.read_bytes()
    with pytest.raises(ValueError, match="proper rigid transform"):
        load_registration(tmp_path)
    with pytest.raises(ValueError, match="proper rigid transform"):
        read_pose_snapshot(tmp_path)
    assert (path.read_bytes(), covariance_path(tmp_path).read_bytes()) == (corrupted, previous[1])


def test_rigid_transform_accepts_rounding(tmp_path):
    path = transforms_path(tmp_path)
    value = np.diag([1.00000002, 1., 1., 1.00000005]).tolist()

    store_payload(path, TRANSFORMS, {"adjustment_id": "saved", "transforms": {"scan": value}}, root=tmp_path)

    assert load_registration(tmp_path)["transforms"]["scan"] == value


def test_save_checks_icp_block_size(tmp_path):
    """Icp block size is checked before saving."""
    settings = CloudetSettings(registration=RegistrationParams(icp_block_mm=0))
    with pytest.raises(ValueError, match="icp_block_mm: must be positive"):
        save_settings(tmp_path, settings)
    assert not (tmp_path / "settings.json").exists()


def test_icp_block_size_is_checked_on_read(tmp_path):

    write_project_record(tmp_path / "settings.json", SETTINGS, {"registration": {"icp_block_mm": 0}})
    with pytest.raises(ValueError, match="icp_block_mm: must be positive"):
        load_settings(tmp_path)



def test_rejects_invalid_overlap_centre(tmp_path):
    """Rejects a cached overlap center with wrong shape."""
    path = edges_dir(tmp_path) / "index.json"
    path.parent.mkdir(parents=True)
    write_project_record(path, EDGES, {"centers": {"scan": [1, 2]}})
    with pytest.raises(ValueError, match=r"centers.scan"):
        load_payload(path, EDGES)
