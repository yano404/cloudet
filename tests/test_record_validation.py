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
def test_reference_position_link_requires_a_catalog_or_legacy_name(tmp_path, position_name):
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


def test_rejects_the_inverse_coordinate_convention(tmp_path):
    path = transforms_path(tmp_path)
    store_payload(path, TRANSFORMS, {"transforms": {"scan": np.eye(4).tolist()}}, root=tmp_path)
    doc = json.loads(path.read_text())
    doc["body"]["coordinate_convention"] = "registration_to_scan_export"
    path.write_text(json.dumps(doc))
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


def test_missing_covariance_is_not_a_fixed_pose():
    transforms = {scan: np.eye(4) for scan in ("fixed", "estimated", "absent")}
    pose = PoseCovariance(np.eye(6), np.zeros(3), {"estimated": 0}, transforms, frozenset({"fixed"}))
    assert [pose.status(scan) for scan in transforms] == [PoseStatus.FIXED, PoseStatus.ESTIMATED, PoseStatus.ABSENT]


def test_covariance_columns_must_match_the_scan_ids(tmp_path):
    from cloudet.data.pose_files import read_pose_snapshot
    from cloudet.data.registration_files import covariance_path

    store_payload(transforms_path(tmp_path), TRANSFORMS, {"transforms": {"scan": np.eye(4).tolist()}}, root=tmp_path)
    np.savez(covariance_path(tmp_path), covariance=np.eye(6), origin=np.zeros(3),
             scan_ids=np.array(["scan"]), scan_columns=np.empty(0, dtype=np.int64))
    with pytest.raises(ValueError, match="invalid scan columns"):
        read_pose_snapshot(tmp_path)


def test_exact_coincident_faces_have_zero_surface_variance():
    from cloudet.core.plane_uncertainty import delta_from_gaps

    assert delta_from_gaps([0, 0], [0, 0]) == (0, 0)
