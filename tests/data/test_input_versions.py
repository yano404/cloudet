"""A computation's inputs can be checked without relying on its fitted poses."""

import numpy as np
import pytest

from cloudet.data.files import content_digest
from cloudet.data.input_versions import InputSnapshot
from cloudet.data.pose_files import read_pose_snapshot
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.data.formats import EDGES, TRANSFORMS, store_payload
from tests.support.project_records import write_project_record
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.settings import RegistrationParams
from cloudet.register.overlaps import edge_key
from cloudet.register.precheck import precheck
from cloudet.register.results import adjust_project


def two_scans(root):
    save_scans(root, ScanSet([Scan("a", "a.ply", fixed=True), Scan("b", "b.ply")]))


def test_adjust_requires_computed_overlaps(tmp_path):
    two_scans(tmp_path)
    with pytest.raises(ValueError, match="Run Compute overlaps"):
        adjust_project(tmp_path, save=False)


def test_precheck_rejects_stale_icp(tmp_path):
    """Precheck rejects changed icp settings."""
    two_scans(tmp_path)
    index = tmp_path / "registration" / "edges" / "index.json"
    store_payload(index, EDGES, {"params": edge_key(RegistrationParams(voxel_mm=3.0)), "pairs": []}, root=tmp_path)
    assert "ICP settings have changed" in precheck(tmp_path, RegistrationParams(voxel_mm=2.0)).reason


def test_rejects_mixed_pose_adjustments(tmp_path):
    """Pose reader rejects mixed adjustments."""
    transforms = transforms_path(tmp_path)
    store_payload(transforms, TRANSFORMS, {"adjustment_id": "one", "transforms": {"a": np.eye(4).tolist()}},
                  root=tmp_path)
    np.savez(covariance_path(tmp_path), adjustment_id="two")
    with pytest.raises(ValueError, match="different adjustments"):
        read_pose_snapshot(tmp_path)


def test_changed_observations_block_replay(tmp_path):
    """Changed observations prevent reproduction."""
    relative = "registration/markers.json"
    path = tmp_path / relative
    provenance = [{"path": relative, "digest": content_digest(b"before")}]
    snapshot = InputSnapshot(tmp_path, {path: b"after"})
    with pytest.raises(ValueError, match="changed since"):
        snapshot.require(provenance)


def test_missing_observations_are_recorded(tmp_path):
    from cloudet.data.files import capture_reads
    from cloudet.data.markers import load_markers, markers_path
    from cloudet.data.records import record_inputs

    with capture_reads(include_missing=True) as records:
        assert load_markers(tmp_path) is None
    assert records == {markers_path(tmp_path).resolve(): None}
    assert record_inputs(tmp_path, records)[0]["present"] is False


def test_added_observations_block_replay(tmp_path):
    """New observations prevent reproduction."""
    relative = "registration/markers.json"
    from cloudet.data.markers import MarkerSet, Observation, save_markers

    path = save_markers(tmp_path, MarkerSet([Observation("scan", "marker", (1, 2, 3))]))
    snapshot = InputSnapshot(tmp_path, {path: path.read_bytes()})
    with pytest.raises(ValueError, match="markers.json changed since"):
        snapshot.require([], observations={relative: None})


def test_added_observations_block_publish(tmp_path):
    """New observations prevent publication."""
    path = tmp_path / "registration" / "markers.json"
    path.parent.mkdir()
    snapshot = InputSnapshot(tmp_path, {path: None})
    path.write_bytes(b"new")
    with pytest.raises(ValueError, match="changed during the computation"):
        snapshot.require_current()


def test_rejects_nonconverged_pose(tmp_path):
    """Pose reader refuses nonconverged adjustment."""
    store_payload(transforms_path(tmp_path), TRANSFORMS, {"converged": False, "transforms": {}}, root=tmp_path)
    with pytest.raises(ValueError, match="did not converge"):
        read_pose_snapshot(tmp_path)


def test_convergence_is_a_boolean(tmp_path):
    path = transforms_path(tmp_path)
    path.parent.mkdir(parents=True)
    write_project_record(path, TRANSFORMS, {"converged": "False"})
    with pytest.raises(ValueError, match="converged: expected true or false"):
        read_pose_snapshot(tmp_path)
