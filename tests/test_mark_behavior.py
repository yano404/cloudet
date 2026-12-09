"""Observable Mark editing behavior on a small two-surface project."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QAbstractEventDispatcher, QEventLoop, QTimer, Qt
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QPlainTextEdit, QPushButton, QTreeWidgetItemIterator

from cloudet.app2.window import NewWindow
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.markers import load_markers, markers_path
from cloudet.data.scans import Scan, ScanSet, load_scans, save_scans
from cloudet.data.settings import CloudetSettings, RegistrationParams, ViewSettings, save_settings


FRONT_Z = 12.0
BACK_Z = 0.0
# Small surface noise keeps the adaptive fit away from its zero-residual boundary.
SURFACE_NOISE_MM = 0.006
CYLINDER_DIAMETER_MM = 40.0


def wait_for_result(ready, *, timeout=15_000):
    """Wait for the event dispatcher without using time to order operations."""
    if ready():
        return
    loop = QEventLoop()
    deadline = QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    dispatcher = QAbstractEventDispatcher.instance()

    def check():
        if ready():
            loop.quit()

    dispatcher.aboutToBlock.connect(check)
    try:
        deadline.start(timeout)
        loop.exec()
    finally:
        dispatcher.aboutToBlock.disconnect(check)
    assert ready(), "the expected result did not arrive"


def tree_row(tree, key):
    """Find one Browser row by its attached item data."""
    iterator = QTreeWidgetItemIterator(tree)
    while (row := iterator.value()) is not None:
        if row.data(0, Qt.UserRole) == key:
            return row
        iterator += 1
    raise AssertionError(f"no Browser row for {key!r}")


def parallel_surfaces(random):
    """Create two resolved depths with points at the same image positions."""
    grid_x, grid_y = (axis.ravel() for axis in np.meshgrid(np.arange(-30.0, 30.5, 0.5),
                                                          np.arange(-30.0, 30.5, 0.5)))
    front = np.column_stack((grid_x, grid_y, random.normal(FRONT_Z, SURFACE_NOISE_MM, len(grid_x))))
    back = front.copy()
    back[:, 2] = random.normal(BACK_Z, SURFACE_NOISE_MM, len(back))
    return np.vstack((front, back))


def cylinder_points(random):
    """Create a cylindrical shell of known diameter."""
    angles, heights = (axis.ravel() for axis in np.meshgrid(np.linspace(0.0, 2 * np.pi, 120, endpoint=False),
                                                           np.linspace(-50.0, 50.0, 80)))
    radii = random.normal(CYLINDER_DIAMETER_MM / 2, SURFACE_NOISE_MM, len(angles))
    return np.column_stack((radii * np.cos(angles), radii * np.sin(angles), heights))


@pytest.fixture
def project(tmp_path, request):
    random = np.random.default_rng(12)
    cloud = cylinder_points(random) if getattr(request, "param", "planes") == "cylinder" else parallel_surfaces(random)
    write_ply_xyz(tmp_path / "sample.ply", cloud)
    save_scans(tmp_path, ScanSet([Scan("sample", "sample.ply", fixed=True, n_points=len(cloud))]))
    defaults = CloudetSettings()
    save_settings(tmp_path, CloudetSettings(
        detection=replace(defaults.detection, compute_backend="numpy"),
        view=ViewSettings(display_voxel_size_mm=2.0),
        registration=RegistrationParams(use_edges=False, use_photogrammetry=False),
    ))
    return tmp_path, cloud


@pytest.fixture
def window(project):
    app = QApplication.instance() or QApplication([])
    window = NewWindow(project[0])
    window.raise_errors = True
    window.show()
    app.processEvents()
    yield window
    if window.mark_host is not None:
        window.mark_host.model.discard_all()
    window.close()
    assert not window.errors


@pytest.fixture
def mark(window):
    window.ws_buttons["mark"].click()
    host = window.mark_host
    wait_for_result(lambda: host.open_scan == "sample" and host.base_display_xyz is not None)
    host.plotter.camera_position = [(0.0, 0.0, 150.0), (0.0, 0.0, 6.0), (0.0, 1.0, 0.0)]
    return host


def pick_back(mark):
    """Send a hit on the rear surface through the public Pick callback."""
    mark.groups_panel.pick_point((0.0, 0.0, BACK_Z))
    return mark.active_group()


def add_surface_group(mark, indices):
    """Prepare a selected point group without fitting it."""
    return mark.model.add_group(indices, clicked=(0.0, 0.0, FRONT_Z), coarse_plane=(0, 0, 1, -FRONT_Z))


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
    return mark.model.add_group(front_indices(cloud), fit={"circles": [circle]})


def test_reopening_workspace_keeps_the_mark_session(window):
    """WN-020"""
    assert window.workspace == "register"
    assert window.mark_host is None
    window.ws_buttons["mark"].click()
    opened = window.mark_host
    window.ws_buttons["register"].click()
    window.ws_buttons["mark"].click()
    assert window.mark_host is opened


def test_add_scan_registers_the_selected_file(mark, project, monkeypatch):
    """MK-002"""
    root, cloud = project
    selected = root / "second.ply"
    write_ply_xyz(selected, cloud)
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_args: ([str(selected)], ""))
    monkeypatch.setattr(QDialog, "exec", lambda _dialog: QDialog.Accepted)
    button = next(button for button in mark.findChildren(QPushButton) if button.text() == "Add scans")
    action = next(action for action in button.menu().actions() if action.text().startswith("PLY files"))
    action.trigger()
    assert [scan.cloud for scan in load_scans(root)] == ["sample.ply", "second.ply"]


def test_pick_keeps_original_points_missing_from_the_display(mark, project):
    """MK-005"""
    group = pick_back(mark)
    original_points = project[1][group["indices"]]
    rendered = set(map(tuple, mark.base_display_xyz))
    assert any(tuple(point) not in rendered for point in original_points)


def test_depth_buttons_replace_the_pick_in_place(mark, project):
    """MK-006"""
    group = pick_back(mark)
    tools = mark.groups_panel
    assert tools.depth_label.text() == "1 / 2"
    tools.depth_next_btn.click()
    assert tools.depth_label.text() == "2 / 2"
    assert mark.active_group()["id"] == group["id"]
    np.testing.assert_allclose(project[1][mark.active_group()["indices"], 2], BACK_Z, atol=0.04)
    tools.depth_prev_btn.click()
    np.testing.assert_allclose(project[1][mark.active_group()["indices"], 2], FRONT_Z, atol=0.04)


@pytest.mark.parametrize("snap, expected_z", [(True, FRONT_Z), (False, BACK_Z)])
def test_nearer_surface_option_controls_the_pick_start(mark, project, snap, expected_z):
    """MK-007"""
    mark.groups_panel.snap_front_cb.setChecked(snap)
    group = pick_back(mark)
    np.testing.assert_allclose(project[1][group["indices"], 2], expected_z, atol=0.04)


def test_pick_can_leave_a_group_unfitted(mark):
    """MK-010"""
    mark.groups_panel.autofit_cb.click()
    assert pick_back(mark)["fit"] is None


def test_fit_all_fits_each_group(mark, project):
    """MK-015"""
    front = front_indices(project[1])
    add_surface_group(mark, front[::2])
    add_surface_group(mark, front[1::2])
    mark.fit_all_btn.click()
    assert len(mark.groups) == 2
    assert all(group["fit"].get("planes") for group in mark.groups)


def test_multi_plane_fit_preserves_both_surface_levels(mark, project):
    """MK-011"""
    group_id = add_surface_group(mark, np.arange(len(project[1])))
    mark.model.select(group_id)
    mark.groups_panel.multiplane_cb.click()
    mark.fit_btn.click()
    planes = mark.active_group()["fit"]["planes"]
    assert len(planes) == 2
    np.testing.assert_allclose(sorted(-plane["d"] / plane["normal"][2] for plane in planes),
                               [BACK_Z, FRONT_Z], atol=0.002)


def test_group_visibility_is_changed_from_the_browser(mark, project):
    """MK-004"""
    group_id = add_surface_group(mark, front_indices(project[1]))
    row = tree_row(mark.tree, ("group", group_id))
    assert row.checkState(0) == Qt.Checked
    row.setCheckState(0, Qt.Unchecked)
    wait_for_result(lambda: not mark.get_group(group_id)["visible"])


def test_merge_uses_the_union_of_the_selected_points(mark, project):
    """MK-016"""
    front = front_indices(project[1])
    first = add_surface_group(mark, front[::2])
    second = add_surface_group(mark, front[1::2])
    for group_id in (first, second):
        tree_row(mark.tree, ("group", group_id)).setSelected(True)
    mark.merge_btn.click()
    assert len(mark.groups) == 1
    np.testing.assert_array_equal(mark.active_group()["indices"], front)


@pytest.mark.parametrize("project", ["cylinder"], indirect=True)
def test_fixed_cylinder_diameter_is_used_by_the_fit(mark, project):
    """MK-048"""
    tools = mark.groups_panel
    tools.fit_kind_cb.setCurrentIndex(tools.fit_kind_cb.findData("cylinder"))
    group_id = mark.model.add_group(np.arange(len(project[1])), clicked=(CYLINDER_DIAMETER_MM / 2, 0.0, 0.0))
    mark.model.select(group_id)
    fixed_diameter = CYLINDER_DIAMETER_MM + 0.08
    tools.diameter_mm_spin.setValue(fixed_diameter)
    tools.diameter_fixed_cb.click()
    mark.fit_btn.click()
    assert mark.active_group()["fit"]["cylinders"][0]["diameter_mm"] == pytest.approx(fixed_diameter)
    tools.diameter_fixed_cb.click()
    mark.fit_btn.click()
    assert mark.active_group()["fit"]["cylinders"][0]["diameter_mm"] == pytest.approx(CYLINDER_DIAMETER_MM, abs=0.01)


@pytest.fixture
def duplicate_stickers(mark, project):
    put_sticker(mark, project[1], name="FIRST")
    put_sticker(mark, project[1], name="SECOND", x=0.5)
    mark.save_all_btn.click()
    return mark.scans_panel


def test_export_cancel_preserves_the_saved_marker_record(duplicate_stickers, project, monkeypatch):
    """MK-038"""
    root, _ = project
    path = markers_path(root)
    before = path.read_bytes()
    confirmations = []

    def reject(dialog):
        confirmations.append(dialog.findChild(QPlainTextEdit).toPlainText())
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec", reject)
    duplicate_stickers.mk_export_btn.click()
    assert confirmations and "one sticker fitted twice" in confirmations[0]
    assert path.read_bytes() == before


def test_export_options_control_warned_circles_and_observation_sigma(mark, project, monkeypatch):
    """MK-041"""
    root, cloud = project
    put_sticker(mark, cloud, status="warn")
    mark.save_all_btn.click()
    scans = mark.scans_panel
    scans.mk_warned_cb.click()
    scans.mk_sigma_spin.setValue(0.23)
    monkeypatch.setattr(QDialog, "exec", lambda _dialog: QDialog.Accepted)
    scans.mk_export_btn.click()
    markers = load_markers(root)
    assert [observation.marker for observation in markers.observations] == ["TEST_STICKER"]
    assert markers.observations[0].sigma_mm == pytest.approx(0.23)


def test_warning_dialog_names_the_overlapping_circles(duplicate_stickers, monkeypatch):
    """MK-043"""
    messages = []

    def read(dialog):
        messages.append(dialog.findChild(QPlainTextEdit).toPlainText())
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec", read)
    assert duplicate_stickers.mk_warn_btn.isEnabled()
    duplicate_stickers.mk_warn_btn.click()
    assert messages and "one sticker fitted twice" in messages[0]


def test_measure_marker_points_updates_the_selected_scan(mark, project):
    """MK-044"""
    group_id = put_sticker(mark, project[1], measured=False)
    mark.scans_panel.mk_measure_btn.click()
    circle = mark.get_group(group_id)["fit"]["circles"][0]
    assert circle["dot"]["n_dot"] > 0
    assert mark.scans_panel.ms_dirty()
