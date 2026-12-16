"""Small projects with real Register inputs and overlapping planar scans."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np
import pytest

from cloudet.gui.window import ProjectWindow
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.object_faces import Face, Obj
from cloudet.data.objects import Objects
from cloudet.data.object_storage import save_objects
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.registration_files import transforms_path
from cloudet.data.scans import DevicePosition, Scan, ScanSet, save_scans
from cloudet.data.settings import CloudetSettings, RegistrationParams, save_settings
from cloudet.register.overlaps import compute_edges
from cloudet.register.results import adjust_project
from tests.support.window_actions import wait_for_result


def walls(points_per_wall=20_000):
    """Sample three nearly planar surfaces that constrain all six pose parameters."""
    random = np.random.default_rng(14)
    samples = []
    for axis in range(3):
        points = random.uniform(0.0, 170.0, (points_per_wall, 3))
        points[:, axis] = random.normal(0.0, 0.02, len(points)) + 30.0
        samples.append(points)
    return np.vstack(samples)


def save_scans_at_positions(root):
    """Write two scans at different device positions."""
    datum = DevicePosition("datum", "Datum")
    side = DevicePosition("side", "Side")
    cloud = walls()
    for name, points in (("a", cloud), ("b", cloud + [0.5, -0.3, 0.25])):
        write_ply_xyz(root / f"{name}.ply", points)
    save_scans(root, ScanSet([Scan("a", "a.ply", fixed=True, position_id=datum.id),
                             Scan("b", "b.ply", position_id=side.id)], (datum, side)))


def basic_project(root):
    """Write positions, cones, photo points and a saved comparison frame."""
    save_scans_at_positions(root)
    params = RegistrationParams(use_edges=False, use_photogrammetry=False, variance_components=False)
    save_settings(root, CloudetSettings(registration=params))
    cones = [(30.0, 100.0, 80.0), (170.0, 30.0, 100.0), (100.0, 130.0, 30.0), (50.0, 150.0, 90.0)]
    values = [Observation(scan, f"T{number}", tuple(np.asarray(xyz) + offset), position_id=position)
              for scan, position, offset in (("a", "datum", np.zeros(3)),
                                              ("b", "side", np.array([0.65, -0.3, 0.25])))
              for number, xyz in enumerate(cones, 1)]
    save_markers(root, MarkerSet(values, sigma_mm=0.03))
    save_photogrammetry(root, PhotoSet([PhotoPoint("P1", (110.0, 120.0, 30.0)),
                                      PhotoPoint("P2", (200.0, 80.0, 30.0)),
                                      PhotoPoint("P3", (120.0, 30.0, 60.0))]))
    identity = np.eye(4)
    shifted = identity.copy()
    shifted[:3, 3] = [-0.5, 0.3, -0.25]
    doc = {"adjustment_id": "register-testbed",
           "transforms": {"a": identity.tolist(), "b": shifted.tolist()},
           "created": "2026-01-01T00:00:00+00:00", "converged": True,
           "reference": {"kind": "scan", "scan": "a"}, "used_observations": {"cones": True}}
    store_payload(transforms_path(root), TRANSFORMS, doc, root=root)
    return params


@contextmanager
def project_window(root):
    """Open a test window and close it after discarding edits left by the test."""
    window = ProjectWindow(root)
    window.actions.raise_errors = True
    try:
        yield window
    finally:
        if not window.closed:
            if window.mark_page is not None and window.project_state.mark is not None:
                window.project_state.mark.discard_all()
            assert window.close()


@contextmanager
def open_window(qtbot, root: Path, *, wait_for_register=True):
    """Show a Register window and wait for its startup work, when required."""
    with project_window(root) as window:
        window.show()
        if wait_for_register:
            wait_for_result(qtbot, lambda: not window.job_queue.active and window.register_panes.objects_tab.reads.worker is None)
        yield window
    qtbot.waitUntil(lambda: not window.isVisible())
    assert not window.actions.errors


@pytest.fixture
def root(tmp_path):
    basic_project(tmp_path)
    return tmp_path


@pytest.fixture
def register(qtbot, root):
    with open_window(qtbot, root) as window:
        yield window


@pytest.fixture
def objects_root(root):
    save_objects(root, Objects([Obj("frame", "Frame", faces=[Face("front", "Front", photo=("P1",))]),
                                Obj("rail", "Rail", faces=[Face("side", "Side")])]))
    return root


@pytest.fixture
def objects_window(qtbot, objects_root):
    with open_window(qtbot, objects_root) as window:
        yield window


@pytest.fixture(scope="module")
def adjusted_template(tmp_path_factory):
    root = tmp_path_factory.mktemp("paired-scans")
    params = basic_project(root)
    params = replace(params, use_edges=True, min_overlap_points=500, min_blocks=3, min_inliers=400,
                     icp_block_mm=50.0, face_gap_block_mm=50.0)
    save_settings(root, CloudetSettings(registration=params))
    overlaps = compute_edges(root, params)
    assert next(iter(overlaps.records.values())).status == "ok"
    adjust_project(root, params)
    return root


@pytest.fixture
def overlap_root(adjusted_template, tmp_path):
    return Path(shutil.copytree(adjusted_template, tmp_path / "project"))


@pytest.fixture
def overlap_window(qtbot, overlap_root):
    with open_window(qtbot, overlap_root) as window:
        yield window
