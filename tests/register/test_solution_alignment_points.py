"""Compare uses scan bounds supported by the current source clouds."""

from itertools import product
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.cache_paths import registration_points_paths, scan_cache_dir
from cloudet.data.cloud_identity import prepare_cloud_identity
from cloudet.data.files import file_digest
from cloudet.data.formats import TRANSFORMS, load_payload, store_payload
from cloudet.data.registration_files import ACTIVE_SOLUTION, transforms_path
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.settings import load_settings
from cloudet.data.solutions import record_solution, save_solution
from cloudet.register.overlap_cache import prepare_overlap_points
from cloudet.register.solution_align import ALIGN_ALL, ALIGN_FIXED, AlignmentLimit
from cloudet.register.solution_comparison import compare_solutions


@pytest.fixture
def compared_scans(tmp_path):
    centres = {"A": (0., 0., 0.), "B": (100., 0., 0.), "C": (0., 100., 0.)}
    corners = np.array(list(product((-8., 8.), (-6., 6.), (-4., 4.))))
    # The low x corners merge differently with no thinning, at 2 mm and at 4 mm.
    low = corners[corners[:, 0] < 0]
    xyz = np.vstack((corners, low + (1., 0., 0.), low + (3., 0., 0.)))
    scans = {name: Scan(name, f"{name}.ply") for name in centres}
    for name, scan in scans.items():
        write_ply_xyz(tmp_path / scan.cloud, xyz + centres[name])
    save_scans(tmp_path, ScanSet(list(scans.values())))
    for solution, moved in ((ACTIVE_SOLUTION, False), ("alternate", True)):
        transforms = {name: np.eye(4) for name in centres}
        if moved:
            transforms["A"][:3, :3] = Rotation.from_rotvec([0., 0., .02]).as_matrix()
            transforms["A"][:3, 3] = [4., -5., 0.]
        identity = f"adjustment-{moved}"
        store_payload(transforms_path(tmp_path, solution), TRANSFORMS,
                      {"adjustment_id": identity, "reference": {"kind": "scan", "scan": "B"}, "converged": True,
                       "transforms": {name: pose.tolist() for name, pose in transforms.items()},
                       "scans": {name: {"center": center} for name, center in centres.items()}}, root=tmp_path)
        if moved:
            save_solution(tmp_path, record_solution(solution, {}, adjustment_id=identity))
    for name in ("B", "C"):
        _cache(tmp_path, scans[name], 2.)
    return tmp_path, scans, xyz


def _cache(root, scan, voxel):
    return prepare_overlap_points(root, scan, voxel, prepare_cloud_identity(root / scan.cloud))


def _compare(root):
    return compare_solutions(root, load_settings(root).registration, ACTIVE_SOLUTION, "alternate")


def test_unidentified_point_box_uses_recorded_centre(compared_scans):
    root, _, xyz = compared_scans
    before = _compare(root)
    points, metadata = registration_points_paths(root, "A", 2.)
    points.parent.mkdir(parents=True)
    np.save(points, xyz + (1000., 0., 0.))
    original = points.read_bytes()

    compared = _compare(root)

    assert compared["moves"].mode == ALIGN_ALL
    np.testing.assert_array_equal(compared["align"]["points"]["A"], [[0., 0., 0.]])
    np.testing.assert_array_equal(compared["moves"].G, before["moves"].G)
    assert points.read_bytes() == original
    assert not metadata.exists()


@pytest.mark.parametrize("invalid", ["foreign metadata", "non-XYZ coordinates"])
def test_another_verified_voxel_is_used_when_the_preferred_cache_is_wrong(compared_scans, invalid):
    root, scans, xyz = compared_scans
    _cache(root, scans["A"], 4.)
    expected = _compare(root)
    _cache(root, scans["A"], 2.)
    points, metadata = registration_points_paths(root, "A", 2.)
    if invalid == "foreign metadata":
        _, foreign = registration_points_paths(root, "B", 2.)
        metadata.write_bytes(foreign.read_bytes())
        np.save(points, xyz + (1000., 0., 0.))
    else:
        np.save(points, xyz[:, :2])
    original = (points.read_bytes(), metadata.read_bytes())

    compared = _compare(root)

    np.testing.assert_array_equal(compared["moves"].G, expected["moves"].G)
    np.testing.assert_allclose(compared["align"]["points"]["A"][-1], [2 / 3, 0., 0.])
    assert (points.read_bytes(), metadata.read_bytes()) == original


def test_verified_two_millimetres_is_preferred(compared_scans):
    root, scans, _ = compared_scans
    _cache(root, scans["A"], 0.)
    _cache(root, scans["A"], 4.)
    _cache(root, scans["A"], 2.)

    compared = _compare(root)

    points = compared["align"]["points"]["A"]
    assert len(points) == 9
    np.testing.assert_array_equal(points[-1], [.25, 0., 0.])
    assert len(list(scan_cache_dir(root, "A").glob("register_v*.npy"))) == 3


def test_no_verified_box_or_saved_centre_keeps_existing_alignment_limit(compared_scans):
    root, _, xyz = compared_scans
    points, _ = registration_points_paths(root, "A", 2.)
    points.parent.mkdir(parents=True)
    np.save(points, xyz + (1000., 0., 0.))
    for solution in (ACTIVE_SOLUTION, "alternate"):
        path = transforms_path(root, solution)
        registration = load_payload(path, TRANSFORMS)
        del registration["scans"]["A"]["center"]
        store_payload(path, TRANSFORMS, registration, root=root)

    compared = _compare(root)

    assert "A" not in compared["align"]["points"]
    assert compared["moves"].mode == ALIGN_FIXED
    assert compared["moves"].limit is AlignmentLimit.TOO_FEW_CENTRES
    assert compared["moves"].anchor == "B"


def test_cancel_while_hashing_uses_no_unverified_box_or_saved_changes(compared_scans):
    root, scans, _ = compared_scans
    _cache(root, scans["A"], 2.)
    (root / "A.ply").touch()
    observed_digests = []
    paths = (*registration_points_paths(root, "A", 2.), root / "A.ply",
             transforms_path(root), transforms_path(root, "alternate"))
    original = [path.read_bytes() for path in paths]

    def observe(frame, event, _result):
        if event == "call" and frame.f_code is file_digest.__code__:
            path = frame.f_locals["path"]
            if str(path).endswith(".ply"):
                observed_digests.append(path.name)

    sys.setprofile(observe)
    try:
        report = compare_solutions(root, load_settings(root).registration, ACTIVE_SOLUTION, "alternate",
                                   cancelled=lambda: bool(observed_digests))
    finally:
        sys.setprofile(None)

    assert report is None
    assert observed_digests == ["A.ply"]
    assert [path.read_bytes() for path in paths] == original
