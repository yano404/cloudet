"""Photo project records and shared window fixtures."""

from contextlib import ExitStack
import os

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.overlap_files import IcpResult
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.register import overlaps
from cloudet.register.overlaps import EdgeRecord, EdgeSet
from tests.support.object_samples import named_photo_points


def project_walls(n_side=150, step=2.0):
    """Sample three perpendicular planes in scan coordinates."""
    axis = np.arange(n_side) * step
    grid_u, grid_v = np.meshgrid(axis, axis)
    u, v = grid_u.ravel(), grid_v.ravel()
    zero = np.zeros_like(u)
    return np.vstack([np.c_[zero, u, v], np.c_[u, zero, v], np.c_[u, v, zero]]) + np.array([1000.0, 0.0, 0.0])


def sample_edges(pairs):
    """Provide constrained overlaps for tests that do not run ICP."""
    edges = EdgeSet()
    for (a, b), (blocks, inliers) in pairs.items():
        r = IcpResult(transform=np.eye(4), information=np.eye(6) * 1e4, information_origin=(0.0, 0.0, 0.0),
                      n_correspondences=inliers + 500, n_inliers=inliers, n_information=inliers, rmse_mm=0.02,
                      sigma_mm=0.02, fitness=0.9, n_blocks=blocks, shape_information=np.eye(6))  # a Pre-check reads it
        edges.records[(a, b)] = EdgeRecord(a, b, "ok", 5000, "", r)
    edges.records[("scan_1", "scan_9")] = EdgeRecord("scan_1", "scan_9", "no_overlap", 3)
    return edges


def write_photo_project(root):
    """Write a small project with a fixed reference frame and saved observations."""
    (root / "ply").mkdir(parents=True, exist_ok=True)
    points = project_walls(40, 5.0)
    for sid in ("scan_1", "scan_2"):
        write_ply_xyz(root / "ply" / f"{sid}.ply", points)
    save_scans(root, ScanSet([Scan("scan_1", "ply/scan_1.ply", fixed=True), Scan("scan_2", "ply/scan_2.ply")]))
    save_markers(root, MarkerSet([Observation("scan_1", "T1", (1.0, 2.0, 3.0)),
                                  Observation("scan_2", "T1", (1.1, 2.0, 3.0))], sigma_mm=0.03))
    save_photogrammetry(root, PhotoSet([PhotoPoint(n, tuple(map(float, x))) for n, x in named_photo_points().items()]))
    reg = root / "registration"
    reg.mkdir(exist_ok=True)
    store_payload(reg / "transforms.json", TRANSFORMS, {
        "adjustment_id": "saved-photo-fixture",
        "version": 1, "created": "2026-12-01T00:00:00+00:00", "converged": True, "iterations": 5,
        "params": {"variance_components": True}, "used_observations": {"cones": True, "edges": True},
        "reference": {"kind": "scan", "scan": "scan_1"}, "excluded_edges": [],
        "transforms": {"scan_1": np.eye(4).tolist(), "scan_2": np.eye(4).tolist()},
        "classes": {"markers": {"weight_scale": 1.03}, "edges": {"weight_scale": 0.89}},
        "observations": [{"scan": "scan_1", "marker": "T1", "kind": "cone", "residual_mm": [0.01, 0, 0],
                          "sigma_mm": 0.03, "test": {"chi2": 1.0, "dof": 3, "p": 0.8}}],
        "edges": [{"source": "scan_1", "target": "scan_2", "used": True, "chi2": 6.0, "dof": 6,
                   "test": {"chi2": 7.0, "dof": 6, "p": 0.3}}],
    })
    return root


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    # Record-only fixtures do not need to load Qt.
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def make_photo_window(qapp, tmp_path):
    """Open the project at the point chosen by the test, retaining its layout."""
    # Only window fixtures need the rendering backend.
    from tests.support.register_testbed import project_window

    project = write_photo_project(tmp_path)
    with ExitStack() as windows:
        def open_project(prepare=None):
            if prepare is not None:
                prepare(project)
            return windows.enter_context(project_window(project))

        yield open_project


@pytest.fixture
def photo_window(make_photo_window):
    """Provide a project window before its dock layout is shown."""
    return make_photo_window()


@pytest.fixture
def mark_window(qtbot, make_photo_window):
    """Open Mark's panes and wait for the page to become visible."""
    window = make_photo_window()
    window.show()
    window.set_workspace("mark")
    qtbot.waitUntil(window.mark_page.isVisible)
    return window


@pytest.fixture
def open_inputs(make_photo_window, monkeypatch):
    monkeypatch.setattr(overlaps, "load_edges", lambda root, scans=None: sample_edges({("scan_1", "scan_2"): (20, 9000)}))
    return make_photo_window


@pytest.fixture
def window(open_inputs):
    return open_inputs()
