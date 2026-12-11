"""Three overlapping scans with known poses and reusable ICP inputs."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("open3d")

pytest.importorskip("open3d")

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.settings import RegistrationParams
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.core.se3 import apply, make_transform, so3_exp
from cloudet.data.registration_files import load_registration
from cloudet.register.overlaps import compute_edges


TRUE_POSES = {
    "a": np.eye(4),
    "b": make_transform(so3_exp([4e-4, -3e-4, 5e-4]), [0.4, -0.3, 0.5]),
    "c": make_transform(so3_exp([-2e-4, 5e-4, 1e-4]), [-0.6, 0.2, 0.3]),
}


SCAN_EXTENTS = {"a": (0, 0.0, 350.0), "b": (0, 150.0, 500.0), "c": (1, 0.0, 350.0)}


OVERLAP_SETTINGS = RegistrationParams(min_overlap_points=500, icp_block_mm=50.0, face_gap_block_mm=50.0,
                            min_blocks=5, min_inliers=1000)


def overlapping_walls(rng, n=60000):
    """Three orthogonal 500 mm walls and a Φ114.3 duct."""
    out = []
    for axis in range(3):
        p = rng.uniform(0.0, 500.0, size=(n, 3))
        p[:, axis] = 0.0
        out.append(p)
    th = rng.uniform(0.0, 2 * np.pi, n // 3)
    z = rng.uniform(0.0, 300.0, n // 3)
    out.append(np.c_[250.0 + 57.15 * np.cos(th), 250.0 + 57.15 * np.sin(th), z])
    return np.vstack(out) + np.array([2000.0, -500.0, 1000.0])


def write_overlap_project(tmp_path):
    rng = np.random.default_rng(1)
    base = np.array([2000.0, -500.0, 1000.0])
    (tmp_path / "ply").mkdir()
    for sid, (axis, lo, hi) in SCAN_EXTENTS.items():
        w = overlapping_walls(rng)
        u = w[:, axis] - base[axis]
        w = w[(u >= lo) & (u <= hi)]
        w = w + rng.normal(scale=0.01, size=w.shape)
        write_ply_xyz(tmp_path / "ply" / f"{sid}.ply", apply(np.linalg.inv(TRUE_POSES[sid]), w))
    save_scans(
        tmp_path,
        ScanSet([Scan(sid, f"ply/{sid}.ply", fixed=(sid == "a")) for sid in SCAN_EXTENTS]),
    )
    return tmp_path


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = write_overlap_project(tmp_path_factory.mktemp("reg"))
    edges = compute_edges(root, OVERLAP_SETTINGS)
    return root, edges


def project_with_stickers(project, tmp_path):
    """A copy of ``project`` with 15 stickers seen by every scan: noise 0.05 mm
    along each sticker's normal and 0.4 mm in its face."""
    import shutil

    from cloudet.data.markers import MarkerSet, Observation, save_markers

    root = tmp_path / "proj"
    shutil.copytree(project[0], root)
    rng = np.random.default_rng(7)
    obs = []
    for k in range(15):
        m = np.array([2000.0, -500.0, 1000.0]) + rng.uniform(50, 450, 3)
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        for sid, T in TRUE_POSES.items():
            e = rng.normal(size=3)
            e = n * 0.05 * rng.normal() + 0.4 * (e - n * (e @ n))  # 0.4 per face coordinate
            R = T[:3, :3]
            x = apply(np.linalg.inv(T), (m + e)[None])[0]
            ns = R.T @ n
            obs.append(Observation(
                sid, f"S{k:03d}", tuple(x), kind="sticker", normal=tuple(ns), offset_mm=0.3,
                face_xyz=tuple(x - 0.3 * ns), offset_n=40, offset_sigma_mm=0.01,
            ))
    save_markers(root, MarkerSet(obs, sigma_mm=0.05))
    return root


def keep_stickers(root, keep):
    """Keep only the sticker observations ``keep(obs)`` says to."""
    from dataclasses import replace

    from cloudet.data.markers import load_markers, save_markers

    ms = load_markers(root)
    save_markers(root, replace(ms, observations=[o for o in ms.observations if keep(o)]))


def unadjusted_copy(root):
    """``root`` without the adjustment the module's earlier tests saved in the shared project."""
    import shutil

    reg = root / "registration"
    for f in list(reg.glob("transforms*.json")) + list(reg.glob("covariance*.npz")):
        f.unlink()
    shutil.rmtree(reg / "previous", ignore_errors=True)
    return root


def saved_adjustment_ids(root):
    from cloudet.data.files import file_digest
    from cloudet.data.formats import COMPLETE, TRANSFORMS, load_payload

    current = load_registration(root) or {}
    previous = root / "registration" / "previous"
    if not (previous / "transforms.json").is_file():
        return current.get("adjustment_id"), None
    files = load_payload(previous / "complete.json", COMPLETE)["files"]
    assert files and all(file_digest(previous / name) == digest for name, digest in files.items())
    saved = load_payload(previous / "transforms.json", TRANSFORMS)
    return current.get("adjustment_id"), saved["adjustment_id"]


def project_with_cones(project, tmp_path):
    import shutil

    from cloudet.data.markers import MarkerSet, Observation, save_markers

    root = tmp_path / "proj"
    shutil.copytree(project[0], root)
    sticker = Observation("c", "S001", (5, 5, 5.3), kind="sticker", normal=(0, 0, 1), offset_mm=0.3,
                          face_xyz=(5, 5, 5), offset_n=500, offset_sigma_mm=0.002)
    save_markers(root, MarkerSet([Observation("a", "OLD", (0, 0, 0)), sticker], sigma_mm=0.03))
    return root, sticker
