"""Small measured projects with known source rows."""

import os

import numpy as np

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.block_cache import prepare_source_blocks
from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.objects import Face, Objects, Source, save_objects
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.data.scans import Scan, ScanSet, save_scans


def picked_project(root, *, with_photo=False):
    """Put one planar Pick over a five-by-five array of well-supported blocks."""
    rng = np.random.default_rng(100)
    centers = [(60 * row, 60 * col) for row in range(-2, 3) for col in range(-2, 3)]
    xyz = np.vstack([np.c_[rng.uniform(-8., 8., (100, 2)) + xy,
                           rng.normal(0.0, 0.03, 100) + rng.normal(0.0, 0.04)] for xy in centers])
    write_ply_xyz(root / "sample.ply", xyz)
    save_scans(root, ScanSet([Scan("scan", "sample.ply")]))
    face = Face("front", "Front", sources=[Source("pick", "scan", region=np.arange(len(xyz)))])
    if with_photo:
        face.photo = _photo_face(root)
    save_objects(root, Objects(unassigned=[face]))


def _photo_face(root):
    positions = ((-90., -90., 0.06), (90., -90., 0.05), (90., 90., 0.12), (-90., 90., 0.04))
    points = [PhotoPoint(f"ZBOXU{index}", xyz, sigma_mm=0.025) for index, xyz in enumerate(positions, 1)]
    # A point on the opposite side lets the solver determine the sticker thickness direction.
    save_photogrammetry(root, PhotoSet([*points, PhotoPoint("ZBOXB1", (0., 0., -60.))]))
    registration = {
        "adjustment_id": "with_photo", "reference": {"kind": "photogrammetry"}, "converged": True,
        "transforms": {"scan": np.eye(4).tolist()}, "scans": {"scan": {"fixed": True}},
        "photogrammetry": {"similarity": {"rotation": np.eye(3).tolist(), "translation": [0., 0., 0.], "scale": 1.}},
    }
    store_payload(transforms_path(root), TRANSFORMS, registration, root=root)
    np.savez(covariance_path(root), covariance=np.zeros((0, 0)), origin=np.zeros(3),
             scan_ids=np.array([], dtype=str), scan_columns=np.array([], dtype=int), adjustment_id="with_photo")
    return tuple(point.name for point in points)


def placed_scan_project(root):
    """Write two dense patches of the same plane with a common registered frame."""
    grid = np.arange(-100., 101.)
    uu, vv = np.meshgrid(grid, grid)
    points = np.c_[uu.ravel(), vv.ravel(), np.sin(uu.ravel()) * .03]
    display = {"first": points, "second": points + (30., 0., 0.)}
    scans = ScanSet([Scan(name, f"{name}.ply", fixed=True) for name in display])
    for scan in scans:
        path = root / scan.cloud
        write_ply_xyz(path, display[scan.id])
        os.utime(path, ns=(1_000_000_000, 1_000_000_000))
        prepare_source_blocks(root, scan.id, path)
    save_scans(root, scans)
    registration = {
        "adjustment_id": "placed", "reference": {"kind": "scan", "scan": "first"},
        "converged": True, "transforms": {scan.id: np.eye(4).tolist() for scan in scans},
        "scans": {scan.id: {"fixed": True} for scan in scans},
    }
    store_payload(transforms_path(root), TRANSFORMS, registration, root=root)
    np.savez(covariance_path(root), covariance=np.zeros((0, 0)), origin=np.zeros(3),
             scan_ids=np.array([], dtype=str), scan_columns=np.array([], dtype=int), adjustment_id="placed")
    return display
