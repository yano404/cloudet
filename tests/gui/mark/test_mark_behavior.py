"""Observable Mark editing behavior on a small two-surface project."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtWidgets import QDialog, QFileDialog, QPlainTextEdit, QPushButton

from cloudet.gui.window import ProjectWindow
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.markers import load_markers, markers_path
from cloudet.data.scans import Scan, ScanSet, load_scans, save_scans
from cloudet.data.settings import CloudetSettings, RegistrationParams, save_settings
from tests.support.window_actions import tree_rows
from tests.support.window_actions import wait_for_result


FRONT_Z = 12.0
BACK_Z = 0.0
# Small surface noise keeps the adaptive fit away from its zero-residual boundary.
SURFACE_NOISE_MM = 0.006


pytestmark = pytest.mark.rendering


def tree_row(tree, key):
    """Find a Browser index by its stable attached selection key."""
    return next(index for index in tree_rows(tree.model()) if index.data(Qt.UserRole) == key)


def select_tree_row(tree, key):
    """Add the Browser row to the selection."""
    tree.selectionModel().select(tree_row(tree, key), QItemSelectionModel.Select | QItemSelectionModel.Rows)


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


def test_reopening_keeps_session(window):
    """WN-020

    Reopening workspace keeps the mark session.
    """
    assert window.workspace == "register"
    assert window.mark_page is None
    window.toolbar.commands["mark"].trigger()
    opened = window.mark_page
    window.toolbar.commands["register"].trigger()
    window.toolbar.commands["mark"].trigger()
    assert window.mark_page is opened


def test_add_scan_records_chosen_file(mark, project, monkeypatch):
    """MK-002

    Add scan registers the selected file.
    """
    root, cloud = project
    selected = root / "second.ply"
    write_ply_xyz(selected, cloud)
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_args: ([str(selected)], ""))
    monkeypatch.setattr(QDialog, "exec", lambda _dialog: QDialog.Accepted)
    browser = mark.window().dockset.docks["mark_browser"]
    button = next(button for button in browser.findChildren(QPushButton) if button.text() == "Add scans")
    action = next(action for action in button.menu().actions() if action is mark.window().add_ply_files_action)
    action.trigger()
    assert [scan.cloud for scan in load_scans(root)] == ["sample.ply", "second.ply"]


def test_pick_keeps_hidden_detail(mark, project, qtbot):
    """MK-005

    Pick keeps original points missing from the display.
    """
    group = pick_back(mark, qtbot)
    original_points = project[1][group["indices"]]
    rendered = set(map(tuple, mark.state.base_display_xyz))
    assert any(tuple(point) not in rendered for point in original_points)


def test_depth_replaces_pick(mark, project, qtbot):
    """MK-006

    Depth buttons replace the pick in place.
    """
    group = pick_back(mark, qtbot)
    tools = mark.browser
    assert tools.depth_label.text() == "1 / 2"
    tools.depth_next_btn.click()
    wait_for_mark(qtbot, mark)
    assert tools.depth_label.text() == "2 / 2"
    assert mark.edits.active_plane()["id"] == group["id"]
    np.testing.assert_allclose(project[1][mark.edits.active_plane()["indices"], 2], BACK_Z, atol=0.04)
    tools.depth_prev_btn.click()
    wait_for_mark(qtbot, mark)
    np.testing.assert_allclose(project[1][mark.edits.active_plane()["indices"], 2], FRONT_Z, atol=0.04)


@pytest.mark.parametrize("snap, expected_z", [(True, FRONT_Z), (False, BACK_Z)])
def test_nearer_option_changes_pick_start(mark, project, snap, expected_z, qtbot):
    """MK-007

    Nearer surface option controls the pick start.
    """
    mark.browser.snap_front_cb.setChecked(snap)
    group = pick_back(mark, qtbot)
    np.testing.assert_allclose(project[1][group["indices"], 2], expected_z, atol=0.04)


def test_pick_can_leave_a_group_unfitted(mark, qtbot):
    """MK-010"""
    mark.browser.autofit_cb.click()
    assert pick_back(mark, qtbot)["fit"] is None


def test_fit_all_fits_each_group(mark, project, qtbot):
    """MK-015"""
    front = front_indices(project[1])
    add_surface_group(mark, front[::2])
    add_surface_group(mark, front[1::2])
    mark.browser.fit_all_btn.click()
    wait_for_mark(qtbot, mark)
    assert len(mark.edits.planes) == 2
    assert all(group["fit"].get("plane") for group in mark.edits.planes)


def test_separation_makes_one_row_per_plane(mark, project, qtbot, monkeypatch):
    """Separating a pick creates one coloured row per plane."""
    from cloudet.core.plane_geometry import Plane
    from cloudet.gui.mark import plane_actions

    points = project[1]
    geometry = Plane((0.0, 0.0, 1.0), -FRONT_Z)

    def combined_pick(*args):
        return np.arange(len(points)), geometry, {"compute_backend": "numpy", "ransac_backend": "seeded_cpu"}

    monkeypatch.setattr(plane_actions, "pick_mark_plane", combined_pick)
    mark.browser.multiplane_cb.click()
    mark.browser.plane_actions.pick_point((0.0, 0.0, FRONT_Z))
    wait_for_mark(qtbot, mark)
    first, second = mark.edits.planes
    assert not np.array_equal(first["color"], second["color"])
    rows = [tree_row(mark.browser.tree, ("plane", plane["id"])) for plane in (first, second)]
    assert all(row.model().rowCount(row) == 0 for row in rows)
    planes = [row["fit"]["plane"] for row in (first, second)]
    np.testing.assert_allclose(sorted(-plane["d"] / plane["normal"][2] for plane in planes),
                               [BACK_Z, FRONT_Z], atol=0.002)


def test_browser_changes_visibility(qtbot, mark, project):
    """MK-004

    Group visibility is changed from the browser.
    """
    plane_id = add_surface_group(mark, front_indices(project[1]))
    row = tree_row(mark.browser.tree, ("plane", plane_id))
    assert row.data(Qt.CheckStateRole) == Qt.Checked
    row.model().setData(row, Qt.Unchecked, Qt.CheckStateRole)
    wait_for_result(qtbot, lambda: not mark.edits.get_plane(plane_id)["visible"])


def test_merge_unites_selected_points(qtbot, mark, project, monkeypatch):
    """MK-016"""
    front = front_indices(project[1])
    first = add_surface_group(mark, front[::2])
    second = add_surface_group(mark, front[1::2])
    for plane_id in (first, second):
        select_tree_row(mark.browser.tree, ("plane", plane_id))
    monkeypatch.setattr(mark.window().dialogs, "run", lambda _dialog: QDialog.Accepted)
    mark.browser.merge_btn.click()
    wait_for_mark(qtbot, mark)
    assert len(mark.edits.planes) == 1
    np.testing.assert_array_equal(mark.edits.active_plane()["indices"], front)


@pytest.fixture
def duplicate_stickers(mark, project):
    put_sticker(mark, project[1], name="FIRST")
    put_sticker(mark, project[1], name="SECOND", x=0.5)
    mark.browser.save_all_btn.click()
    return mark.stickers


def test_cancel_preserves_markers(duplicate_stickers, project, monkeypatch):
    """MK-038

    Export cancel preserves the saved marker record.
    """
    root, _ = project
    path = markers_path(root)
    before = path.read_bytes()
    confirmations = []

    def reject(dialog):
        confirmations.append(dialog.findChild(QPlainTextEdit).toPlainText())
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec", reject)
    duplicate_stickers.export_button.click()
    assert confirmations and "one sticker fitted twice" in confirmations[0]
    assert path.read_bytes() == before


@pytest.fixture
def exported_warned_sticker(mark, project, monkeypatch):
    root, cloud = project
    put_sticker(mark, cloud, status="warn")
    mark.browser.save_all_btn.click()
    stickers = mark.stickers
    stickers.include_warned.click()
    stickers.sigma.setValue(0.23)
    monkeypatch.setattr(QDialog, "exec", lambda _dialog: QDialog.Accepted)
    stickers.export_button.click()
    return load_markers(root)


def test_exports_warned_circles_on_request(exported_warned_sticker):
    """MK-041

    Export includes warned circles on request.
    """
    assert [observation.marker for observation in exported_warned_sticker.observations] == ["TEST_STICKER"]


def test_export_keeps_requested_sigma(exported_warned_sticker):
    """Export stores the requested observation sigma."""
    assert exported_warned_sticker.observations[0].sigma_mm == pytest.approx(0.23)


def test_warning_names_overlapping_circles(duplicate_stickers, monkeypatch):
    """MK-043

    Warning dialog names the overlapping circles.
    """
    messages = []

    def read(dialog):
        messages.append(dialog.findChild(QPlainTextEdit).toPlainText())
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec", read)
    assert duplicate_stickers.warnings_button.isEnabled()
    duplicate_stickers.warnings_button.click()
    assert messages and "one sticker fitted twice" in messages[0]


def test_measurement_updates_selected_scan(mark, project, qtbot):
    """MK-044

    Measure marker points updates the selected scan.
    """
    plane_id = put_sticker(mark, project[1], measured=False)
    mark.stickers.measure_button.click()
    wait_for_mark(qtbot, mark)
    circle = mark.edits.get_plane(plane_id)["fit"]["circles"][0]
    assert circle["dot"]["n_dot"] > 0
    assert mark.scans.has_dirty_planes()
