"""Small measured projects with known source rows."""

import numpy as np

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.objects import Face, Objects, Source, save_objects
from cloudet.data.scans import Scan, ScanSet, save_scans


def picked_project(root):
    """Put one planar Pick over a five-by-five array of well-supported blocks."""
    rng = np.random.default_rng(100)
    centers = [(60 * row, 60 * col) for row in range(-2, 3) for col in range(-2, 3)]
    xyz = np.vstack([np.c_[rng.uniform(-8., 8., (100, 2)) + xy,
                           rng.normal(0.0, 0.03, 100) + rng.normal(0.0, 0.04)] for xy in centers])
    write_ply_xyz(root / "sample.ply", xyz)
    save_scans(root, ScanSet([Scan("scan", "sample.ply")]))
    face = Face("front", "Front", sources=[Source("pick", "scan", region=np.arange(len(xyz)))])
    save_objects(root, Objects(unassigned=[face]))
