"""Point clouds and fitted surfaces with controlled differences."""

from __future__ import annotations

import numpy as np
import pytest
from cloudet.core.plyio import write_ply_xyz
from cloudet.core.picking import PickParams
from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.data import pose_files
from cloudet.data.layout import scan_dir
from cloudet.register.face_comparison import compare_scans
from cloudet.register.photo_matching import match_project
from cloudet.register.results import adjust_project
from cloudet.surfaces import face_crops
from cloudet.surfaces.face_sampling import band_points, pick_face
from tests.support.photo_network_testbed import PHOTO_SETTINGS, write_photo_network
from tests.support.project_records import save_plane


DOWN = np.array([0.0, 0.0, -1.0])  # a camera above, looking down


NORTH = np.array([0.0, 1.0, 0.0])

# Dimensions of the saved planar patch in its two local axes (mm).
_PATCH_SIZE_MM = (200.0, 100.0)


def provide_pose_snapshot(monkeypatch, pose):
    snapshot = pose_files.PoseSnapshot({}, pose)
    monkeypatch.setattr(pose_files, "read_project_pose_snapshot", lambda _root: snapshot)


def sample_plane(rng, n, size=300.0, noise=0.01, z=0.0):
    xy = rng.uniform(-size / 2, size / 2, (n, 2))
    return np.c_[xy, z + rng.normal(0, noise, n)]


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(11)
    S = sample_plane(rng, 200_000)
    par = sample_plane(rng, 150_000, z=0.4)  # +400 µm, parallel
    tilt = sample_plane(rng, 150_000)
    tilt[:, 2] += 2e-4 * tilt[:, 1]  # 200 µrad about u
    step = sample_plane(rng, 150_000)
    step[step[:, 0] > 50.0, 2] += 0.4  # a 400 µm step at u = 50
    face = pick_face(S, np.arange(len(S)), [0, 0, 0], DOWN, NORTH, PickParams(), scan="S")
    return S, {"par": par, "tilt": tilt, "step": step}, face


def compare_two_scans(face, S, pts, name):
    """S and another scan compared (every scan alike: each one's d is its height minus the other's), from
    their band points over the face. Returns (the other's Gap, S's Gap)."""
    us, ids = band_points(face, S, np.arange(len(S)))
    uo, io = band_points(face, pts, np.arange(len(pts)))
    _f, gaps = compare_scans(face, {"S": (us, ids, "band", None), name: (uo, io, "band", None)})
    return gaps[name], gaps["S"]


def compare_to_reference(face, reference, points, name):
    """Return the gap of one scan to the given reference points."""
    return compare_two_scans(face, reference, points, name)[0]


def write_placed_clouds(tmp_path, monkeypatch, clouds: dict):
    """Write placed scan clouds and supply their poses for gap calculations."""
    for scan, points in clouds.items():
        write_ply_xyz(tmp_path / f"{scan}.ply", points)

    monkeypatch.setattr(face_crops, "scan_cloud_path", lambda root, scan: tmp_path / f"{scan}.ply")
    pose_columns = {scan: 6 * i for i, scan in enumerate(clouds)}
    covariance = np.eye(6 * len(pose_columns)) * 1e-8
    pose = PoseCovariance(covariance, np.zeros(3), pose_columns, {scan: np.eye(4) for scan in pose_columns})
    provide_pose_snapshot(monkeypatch, pose)


def sample_half_plane(rng, n, u_max, z=0.0, noise=0.01):
    p = sample_plane(rng, n, noise=noise, z=z)
    return p[p[:, 0] <= u_max]


def sample_fitted_plane(random, centre, axis_u, axis_v, *, n=4000, noise=0.03):
    """Return the points and fit metadata of a small planar patch."""
    axis_u, axis_v = np.asarray(axis_u, float), np.asarray(axis_v, float)
    normal = np.cross(axis_u, axis_v)
    in_plane = random.uniform(-0.5, 0.5, (n, 2)) * _PATCH_SIZE_MM
    points = (np.asarray(centre) + in_plane[:, :1] * axis_u + in_plane[:, 1:] * axis_v
              + random.normal(0, noise, (n, 1)) * normal)
    fit = {"normal": normal.tolist(), "d": float(-normal @ np.asarray(centre)), "n_points": n,
           "status": "ok", "mad_sigma_mm": noise, "threshold_mm": 0.1, "inlier_local": np.arange(n)}
    return points, fit


def write_fitted_face_project(tmp_path, *, photo=False):
    """Write an adjusted three-scan network with saved parallel patches."""
    root, _truth = write_photo_network(tmp_path)
    if not photo:
        (root / "registration" / "photogrammetry.json").unlink()
    adjust_project(root, PHOTO_SETTINGS)
    if photo:
        match_project(root, PHOTO_SETTINGS)
        adjust_project(root, PHOTO_SETTINGS)
    random = np.random.default_rng(3)
    centres = {
        "a": [(300.0, 1000.0, 700.0), (300.0, 1000.0, 760.0)],
        "b": [(1000.0, 1000.0, 700.0)],
        "c": [(1700.0, 1000.0, 700.0)],
    }
    for scan, positions in centres.items():
        for plane_id, centre in enumerate(positions):
            points, fit = sample_fitted_plane(random, centre, (1, 0, 0), (0, 1, 0))
            indices = np.arange(len(points)) + 10 * plane_id
            save_plane(scan_dir(root, scan), plane_id, f"F_{scan}{plane_id + 1}",
                       points=points, indices=indices, coarse_plane=None, clicked=None, fit_summary={"plane": fit})
    return root
