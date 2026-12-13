"""Malformed inputs fail at their read boundary."""

import json

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz
from cloudet.core.pose_uncertainty import PoseCovariance, PoseStatus
from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.registration_files import load_registration, transforms_path
from cloudet.data.scans import load_scans


def test_scan_switch_must_be_boolean(tmp_path):
    (tmp_path / "scans.json").write_text(json.dumps({"scans": [{"id": "scan", "cloud": "scan.ply", "fixed": "false"}]}))
    with pytest.raises(ValueError, match="fixed: expected true or false"):
        load_scans(tmp_path)


def test_scan_position_must_exist(tmp_path):
    scan = {"id": "scan", "cloud": "scan.ply", "position_id": "absent"}
    (tmp_path / "scans.json").write_text(json.dumps({"scans": [scan]}))
    with pytest.raises(ValueError, match="unknown position"):
        load_scans(tmp_path)


@pytest.mark.parametrize("position_name", ["previous name", "unknown"])
def test_cone_position_needs_known_reference(tmp_path, position_name):
    """Reference position link requires a catalog or legacy name."""
    from cloudet.data.references import References, load_references, save_references
    from cloudet.data.scans import legacy_position_id

    references = References()
    references.set_observation("point", "scan", (1, 2, 3), position="previous name")
    position_id = legacy_position_id(position_name)
    references.set_observation("point", "scan", (1, 2, 3), position_id=position_id)
    save_references(tmp_path, references)
    if position_name == "unknown":
        with pytest.raises(ValueError, match="observations name unknown positions"):
            load_references(tmp_path)
    else:
        assert load_references(tmp_path).point("point").observations[0].position_id == position_id


def test_rejects_inverse_coordinates(tmp_path):
    """Rejects the inverse coordinate convention."""
    path = transforms_path(tmp_path)
    store_payload(path, TRANSFORMS, {"transforms": {"scan": np.eye(4).tolist()}}, root=tmp_path)
    doc = json.loads(path.read_text())
    doc["body"]["coordinate_convention"] = "registration_to_scan_export"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="unsupported coordinate convention"):
        load_registration(tmp_path)


def test_transforms_need_coordinate_rule(tmp_path):
    """Current transforms require a coordinate convention."""
    path = transforms_path(tmp_path)
    store_payload(path, TRANSFORMS, {"transforms": {"scan": np.eye(4).tolist()}}, root=tmp_path)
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
    from cloudet.data.pose_files import read_pose_snapshot
    from cloudet.data.registration_files import covariance_path

    store_payload(transforms_path(tmp_path), TRANSFORMS, {"transforms": {"scan": np.eye(4).tolist()}}, root=tmp_path)
    np.savez(covariance_path(tmp_path), covariance=np.eye(6), origin=np.zeros(3),
             scan_ids=np.array(["scan"]), scan_columns=np.empty(0, dtype=np.int64))
    with pytest.raises(ValueError, match="invalid scan columns"):
        read_pose_snapshot(tmp_path)


def test_coincident_surfaces_have_zero_error():
    """Exact coincident faces have zero surface variance."""
    from cloudet.core.plane_uncertainty import delta_from_gaps

    assert delta_from_gaps([0, 0], [0, 0]) == (0, 0)



def test_mixed_gap_variances_stay_finite():
    from cloudet.core.plane_uncertainty import delta_from_gaps

    variance, sigma = delta_from_gaps([np.sqrt(2), 0, 0, 0, 0, 0], [0, 2, 2, 2, 2, 2])
    assert 0 < variance < 1
    assert 0 < sigma < float("inf")


def test_covariance_requires_psd():
    """Covariance must be positive semidefinite."""
    from cloudet.data.pose_files import validate_covariance

    with pytest.raises(ValueError, match="not positive semidefinite"):
        validate_covariance(np.array([[1.0, 2.0], [2.0, 1.0]]), "test covariance")


@pytest.fixture
def asymmetric_covariance_archive(tmp_path):
    from cloudet.data.registration_files import covariance_path

    store_payload(transforms_path(tmp_path), TRANSFORMS, {"transforms": {"scan": np.eye(4).tolist()}}, root=tmp_path)

    def write(asymmetry):
        covariance = np.eye(6)
        covariance[0, 1] = asymmetry
        np.savez(covariance_path(tmp_path), covariance=covariance, origin=np.zeros(3),
                 scan_ids=np.array(["scan"]), scan_columns=np.zeros(1, dtype=int))
        return tmp_path

    return write


def test_covariance_roundoff_is_symmetrized(asymmetric_covariance_archive):
    from cloudet.data.pose_files import read_pose_snapshot

    root = asymmetric_covariance_archive(1.67e-9)
    covariance = read_pose_snapshot(root).pose.covariance
    assert covariance[0, 1] == covariance[1, 0] == 1.67e-9 / 2


def test_asymmetric_covariance_is_refused(asymmetric_covariance_archive):
    """Covariance larger asymmetry is refused."""
    from cloudet.data.pose_files import read_pose_snapshot

    root = asymmetric_covariance_archive(1e-3)
    with pytest.raises(ValueError, match="expected a symmetric covariance matrix"):
        read_pose_snapshot(root)


def test_columns_cannot_join_positions(tmp_path):
    """Covariance columns cannot join distinct positions."""
    from cloudet.data.pose_files import read_pose_snapshot
    from cloudet.data.registration_files import covariance_path

    store_payload(transforms_path(tmp_path), TRANSFORMS,
                  {"transforms": {"scan_a": np.eye(4).tolist(), "scan_b": np.eye(4).tolist()}}, root=tmp_path)
    np.savez(covariance_path(tmp_path), covariance=np.eye(6), origin=np.zeros(3),
             scan_ids=np.array(["scan_a", "scan_b"]), scan_columns=np.zeros(2, dtype=int))
    with pytest.raises(ValueError, match="different device positions share covariance columns"):
        read_pose_snapshot(tmp_path)


def test_save_refuses_bad_rigid_transform(tmp_path):
    """Invalid rigid transform is refused before saving."""
    path = transforms_path(tmp_path)
    value = np.eye(4)
    value[1, 1] = 2.0
    with pytest.raises(ValueError, match="proper rigid transform"):
        store_payload(path, TRANSFORMS, {"transforms": {"scan": value.tolist()}}, root=tmp_path)
    assert not path.exists()


def test_save_checks_icp_block_size(tmp_path):
    """Icp block size is checked before saving."""
    from cloudet.data.settings import CloudetSettings, RegistrationParams, save_settings

    settings = CloudetSettings(registration=RegistrationParams(icp_block_mm=0))
    with pytest.raises(ValueError, match="icp_block_mm: must be positive"):
        save_settings(tmp_path, settings)
    assert not (tmp_path / "settings.json").exists()


def test_icp_block_size_is_checked_on_read(tmp_path):
    from cloudet.data.settings import load_settings

    (tmp_path / "settings.json").write_text('{"registration": {"icp_block_mm": 0}}')
    with pytest.raises(ValueError, match="icp_block_mm: must be positive"):
        load_settings(tmp_path)



def test_rejects_invalid_overlap_centre(tmp_path):
    """Rejects a cached overlap center with wrong shape."""
    from cloudet.data.formats import EDGES, load_payload
    from cloudet.data.registration_files import edges_dir

    path = edges_dir(tmp_path) / "index.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"centers": {"scan": [1, 2]}}))
    with pytest.raises(ValueError, match=r"centers.scan"):
        load_payload(path, EDGES)
