"""A computation's inputs can be checked without relying on its fitted poses."""

import numpy as np
import pytest

from cloudet.data.files import content_digest
from cloudet.data.input_versions import InputSnapshot
from cloudet.data.pose_files import read_pose_snapshot
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.data.formats import EDGES, TRANSFORMS, store_payload
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.store import RegistrationParams
from cloudet.register.overlaps import edge_key
from cloudet.register.precheck import precheck
from cloudet.register.results import adjust_project


def two_scans(root):
    save_scans(root, ScanSet([Scan("a", "a.ply", fixed=True), Scan("b", "b.ply")]))


def test_adjust_requires_computed_overlaps(tmp_path):
    two_scans(tmp_path)
    with pytest.raises(ValueError, match="Run Compute overlaps"):
        adjust_project(tmp_path, save=False)


def test_precheck_rejects_changed_icp_settings(tmp_path):
    two_scans(tmp_path)
    index = tmp_path / "registration" / "edges" / "index.json"
    store_payload(index, EDGES, {"params": edge_key(RegistrationParams(voxel_mm=3.0)), "pairs": []}, root=tmp_path)
    assert "ICP settings have changed" in precheck(tmp_path, RegistrationParams(voxel_mm=2.0)).reason


def test_pose_reader_rejects_mixed_adjustments(tmp_path):
    transforms = transforms_path(tmp_path)
    store_payload(transforms, TRANSFORMS, {"adjustment_id": "one", "transforms": {"a": np.eye(4).tolist()}},
                  root=tmp_path)
    np.savez(covariance_path(tmp_path), adjustment_id="two")
    with pytest.raises(ValueError, match="different adjustments"):
        read_pose_snapshot(tmp_path)


def test_changed_observations_prevent_reproduction(tmp_path):
    relative = "registration/markers.json"
    path = tmp_path / relative
    provenance = [{"path": relative, "digest": content_digest(b"before")}]
    snapshot = InputSnapshot(tmp_path, {path: b"after"})
    with pytest.raises(ValueError, match="changed since"):
        snapshot.require(provenance)
