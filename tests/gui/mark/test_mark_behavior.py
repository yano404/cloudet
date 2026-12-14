"""Observable Mark editing behavior on a small two-surface project."""

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QFileDialog, QPlainTextEdit, QPushButton

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.markers import load_markers, markers_path
from cloudet.data.scans import load_scans
from tests.support.mark_project import (
    BACK_Z, FRONT_Z, add_surface_group, front_indices, mark, pick_back, project, put_sticker, wait_for_mark, window,
)
from tests.support.window_actions import select_tree_row, tree_row, wait_for_result


pytestmark = pytest.mark.rendering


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


def test_add_scan_commands_share_names(mark):
    window = mark.window()
    browser = window.dockset.docks["mark_browser"]
    button = next(button for button in browser.findChildren(QPushButton) if button.text() == "Add scans")
    commands = button.menu().actions()

    assert [(action, action.text()) for action in commands] == [
        (window.add_ply_files_action, "Add scan files…"),
        (window.add_ply_folder_action, "Add scans from a folder…"),
    ]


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


def test_no_points_ready_to_measure(mark, qtbot):
    scan = mark.state.open_scan
    mark.stickers.measure_marker_points()
    wait_for_mark(qtbot, mark)

    assert mark.window().status_message(workspace="mark") == f"{scan}: no sticker marker points are ready to measure."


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
