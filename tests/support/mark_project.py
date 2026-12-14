"""A Mark project with two planes sharing the same projected footprint."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.settings import CloudetSettings, RegistrationParams, save_settings
from cloudet.gui.window import ProjectWindow
from tests.support.window_actions import wait_for_result


FRONT_Z = 12.0
BACK_Z = 0.0
# Small surface noise keeps the adaptive fit away from its zero-residual boundary.
SURFACE_NOISE_MM = 0.006


def parallel_surfaces(random):
    """Create two resolved depths with points at the same image positions."""
    grid_x, grid_y = (axis.ravel() for axis in np.meshgrid(np.arange(-30.0, 30.5, 0.5),
                                                          np.arange(-30.0, 30.5, 0.5)))
    front = np.column_stack((grid_x, grid_y, random.normal(FRONT_Z, SURFACE_NOISE_MM, len(grid_x))))
    back = front.copy()
    back[:, 2] = random.normal(BACK_Z, SURFACE_NOISE_MM, len(back))
    return np.vstack((front, back))


@pytest.fixture
def project(tmp_path):
    random = np.random.default_rng(12)
    cloud = parallel_surfaces(random)
    write_ply_xyz(tmp_path / "sample.ply", cloud)
    save_scans(tmp_path, ScanSet([Scan("sample", "sample.ply", fixed=True, n_points=len(cloud))]))
    defaults = CloudetSettings()
    save_settings(tmp_path, CloudetSettings(
        detection=replace(defaults.detection, compute_backend="numpy"),
        registration=RegistrationParams(use_edges=False, use_photogrammetry=False),
    ))
    return tmp_path, cloud


@pytest.fixture
def window(qtbot, project):
    window = ProjectWindow(project[0])
    window.preferences.update(display_voxel_size_mm=2.0)
    window.actions.raise_errors = True
    window.show()
    qtbot.waitUntil(lambda: window.windowHandle().isExposed())
    yield window
    if window.mark_page is not None:
        window.project_state.mark.discard_all()
    window.close()
    assert not window.actions.errors


@pytest.fixture
def mark(qtbot, window):
    window.toolbar.commands["mark"].trigger()
    host = window.mark_page
    wait_for_result(qtbot, lambda: host.state.open_scan == "sample" and host.state.base_display_xyz is not None)
    host.window().view3d.plotter.camera_position = [(0.0, 0.0, 150.0), (0.0, 0.0, 6.0), (0.0, 1.0, 0.0)]
    return host


def wait_for_mark(qtbot, mark):
    """Wait for the Mark command to release the window's input."""
    qtbot.waitUntil(lambda: not mark.window().job_queue.sequence.busy, timeout=15_000)


def pick_back(mark, qtbot):
    """Send a hit on the rear surface through the public Pick callback."""
    mark.browser.plane_actions.pick_point((0.0, 0.0, BACK_Z))
    wait_for_mark(qtbot, mark)
    return mark.edits.active_plane()


def add_surface_group(mark, indices):
    """Prepare a selected point group without fitting it."""
    return mark.window().project_state.mark.add_plane(indices, clicked=(0.0, 0.0, FRONT_Z), coarse_plane=(0, 0, 1, -FRONT_Z))


def front_indices(cloud):
    """Point indices on the nearer of the two horizontal surfaces."""
    return np.flatnonzero(cloud[:, 2] > (FRONT_Z + BACK_Z) / 2)


def put_sticker(mark, cloud, *, name="TEST_STICKER", x=0.0, status="ok", measured=True):
    """Seed an existing marker in the editor."""
    center = [x, 0.0, FRONT_Z]
    normal = [0.0, 0.0, 1.0]
    circle = {"circle_index": 0, "name": name, "center": center, "normal": normal,
              "diameter_mm": 20.32, "status": status, "reasons": ["circular_feature"]}
    if measured:
        circle["dot"] = {"face_xyz": center, "normal": normal, "height_mm": 0.2, "n_dot": 12}
    return mark.window().project_state.mark.add_plane(front_indices(cloud), fit={"circles": [circle]})
