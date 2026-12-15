"""Point clouds and fitted surfaces with controlled differences."""

from __future__ import annotations

import numpy as np
import pytest
from cloudet.core.plyio import write_ply_xyz
from cloudet.core.picking import PickParams
from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.data import pose_files
from cloudet.register.face_comparison import compare_scans
from cloudet.surfaces import face_crops
from cloudet.surfaces.face_sampling import band_points, pick_face


DOWN = np.array([0.0, 0.0, -1.0])  # a camera above, looking down


NORTH = np.array([0.0, 1.0, 0.0])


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
