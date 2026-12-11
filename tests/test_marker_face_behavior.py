"""Detection, manual fitting and editing on the Mark Face dock."""

from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox, QTableWidget

from cloudet.gui.window import ProjectWindow
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.settings import CloudetSettings, RegistrationParams, save_settings
from test_mark_behavior import tree_row
from window_actions import button, drag
from window_actions import wait_for_result


MARKER_RADIUS_MM = 10.16
MARKER_CENTRES_MM = ((-25.0, -20.0, 0.31), (25.0, 18.0, 0.30))


pytestmark = pytest.mark.rendering


def marker_cloud():
    """A slightly tilted face with two raised stickers and well sampled rims."""
    random = np.random.default_rng(0)
    coordinates = random.uniform(-60.0, 60.0, (216_000, 2))
    heights = 0.0003 * coordinates[:, 0] + random.normal(0, 0.015, len(coordinates))
    keep = np.ones(len(coordinates), dtype=bool)
    for center_x, center_y, height in MARKER_CENTRES_MM:
        inside = np.hypot(coordinates[:, 0] - center_x, coordinates[:, 1] - center_y) < MARKER_RADIUS_MM
        heights[inside] += height
        keep &= ~inside | (random.random(len(keep)) < 0.3)
    clouds = [np.column_stack((coordinates[keep], heights[keep]))]
    for center_x, center_y, _height in MARKER_CENTRES_MM:
        angles = random.uniform(0, 2 * np.pi, 1_500)
        rim_x = center_x + MARKER_RADIUS_MM * np.cos(angles)
        rim_y = center_y + MARKER_RADIUS_MM * np.sin(angles)
        clouds.append(np.column_stack((rim_x, rim_y, 0.0003 * rim_x + random.normal(0, 0.015, len(angles)))))
    return np.vstack(clouds)


@pytest.fixture
def face_window(qtbot, tmp_path):
    points = marker_cloud()
    write_ply_xyz(tmp_path / "face.ply", points)
    save_scans(tmp_path, ScanSet([Scan("face", "face.ply", fixed=True, n_points=len(points))]))
    save_settings(tmp_path, CloudetSettings(registration=RegistrationParams(use_edges=False, use_photogrammetry=False)))
    app = QApplication.instance() or QApplication([])
    window = ProjectWindow(tmp_path)
    window.raise_errors = True
    window.show()
    window.ws_buttons["mark"].click()
    mark = window.mark_page
    wait_for_result(qtbot, lambda: mark.state.open_scan == "face" and mark.state.base_display_xyz is not None)
    yield window
    for dialog in window.findChildren(QDialog):
        dialog.close()
    mark.window().project_state.mark.discard_all()
    assert window.close()
    qtbot.waitUntil(lambda: not window.isVisible())
    assert not window.errors


@pytest.fixture
def face(qtbot, face_window):
    mark = face_window.mark_page
    plane = {"plane_index": 0, "normal": [0.0, 0.0, 1.0], "d": 0.0,
             "mad_sigma_mm": 0.015, "threshold_mm": 0.5, "n_points": len(mark.state.full_points), "status": "ok"}
    group = mark.window().project_state.mark.add_group(np.arange(len(mark.state.full_points)), fit={"planes": [plane]})
    mark.groups_panel.tree.setCurrentItem(tree_row(mark.groups_panel.tree, ("plane", group, 0)))
    wait_for_result(qtbot, lambda: mark.uv_panel.data is not None and mark.uv_panel.features.feat_detect_btn.isEnabled())
    return mark


def marker_circles(face):
    """Read the fitted circles of the group shown on the Face dock."""
    return face.edits.active_group()["fit"].get("circles", ())


def face_coordinates(face, xyz):
    """Project a scan point onto the face's local axes."""
    basis = face.edits.aux(face.uv_panel.data["plane_entry"])["uv_basis"]
    offset = np.asarray(xyz) - basis["center"]
    return float(offset @ basis["u"]), float(offset @ basis["v"])


def map_point(face, u, v):
    """Locate a face coordinate on the plot widget."""
    plot = face.uv_panel.map_plot.getViewBox()
    return face.uv_panel.plot_widget.mapFromScene(plot.mapViewToScene(QPointF(u, v)))


def screen_point(face, xyz):
    """Locate a scan point on the face plot widget."""
    return map_point(face, *face_coordinates(face, xyz))


def select_region(qtbot, face, center, half_width=13.0):
    """Select a square around a marker on the map."""
    u, v = face_coordinates(face, center)
    start = map_point(face, u - half_width, v - half_width)
    end = map_point(face, u + half_width, v + half_width)
    viewport = face.uv_panel.plot_widget.viewport()
    assert viewport.rect().contains(start) and viewport.rect().contains(end)
    drag(viewport, start, end, Qt.ControlModifier)
    wait_for_result(qtbot, face.uv_panel.fit_region_btn.isEnabled)


def open_candidates(qtbot, face, *, timeout=15_000):
    """Run Detect and find its visible review dialog."""
    face.uv_panel.features.feat_detect_btn.click()

    def candidates():
        return [dialog for dialog in face.findChildren(QDialog)
                if dialog.isVisible() and any(control.text() == "Accept checked"
                                             for control in dialog.findChildren(type(face.uv_panel.features.feat_detect_btn)))]

    wait_for_result(qtbot, lambda: bool(candidates()), timeout=timeout)
    dialog, = candidates()
    return dialog, dialog.findChild(QTableWidget)


def test_detect_opens_a_selectable_candidate_table(qtbot, face):
    """MK-026"""
    dialog, table = open_candidates(qtbot, face)
    assert table.rowCount() == len(MARKER_CENTRES_MM)
    assert not marker_circles(face)
    table.selectRow(1)
    assert table.currentRow() == 1
    assert dialog.isVisible()


def test_accept_uses_only_checked_candidates(qtbot, face):
    """MK-027"""
    dialog, table = open_candidates(qtbot, face)
    for index in range(table.rowCount()):
        table.item(index, 0).setCheckState(Qt.Checked if index == 0 else Qt.Unchecked)
    button(dialog, "Accept checked").click()
    wait_for_result(qtbot, lambda: len(marker_circles(face)) == 1)
    circle, = marker_circles(face)
    assert circle["support_plane_index"] == 0
    assert circle["diameter_mm"] == pytest.approx(2 * MARKER_RADIUS_MM)
    assert min(np.linalg.norm(np.asarray(circle["center"][:2]) - np.asarray(center[:2]))
               for center in MARKER_CENTRES_MM) < 0.05


def test_accept_refuses_candidates_from_a_refitted_plane(face, qtbot):
    dialog, table = open_candidates(qtbot, face)
    table.item(0, 0).setCheckState(Qt.Checked)
    group = face.edits.active_group()
    plane, = group["fit"]["planes"]
    refitted = {**plane, "d": plane["d"] + 0.02}
    face.window().project_state.mark.update_group(group["id"], fit={**group["fit"], "planes": [refitted]})

    button(dialog, "Accept checked").click()

    qtbot.waitUntil(lambda: "detect again" in face.window().status_message(workspace="mark"))
    assert not marker_circles(face)


def test_fits_a_circle_at_the_selected_region(face, qtbot):
    """MK-028"""
    center = MARKER_CENTRES_MM[0]
    select_region(qtbot, face, center)
    face.uv_panel.fit_region_btn.click()
    qtbot.waitUntil(lambda: bool(marker_circles(face)))
    circle, = marker_circles(face)
    np.testing.assert_allclose(circle["center"][:2], center[:2], atol=0.3)
    assert circle["diameter_mm"] == pytest.approx(2 * MARKER_RADIUS_MM)


def test_escape_cancels_a_pending_marker_click(face):
    """MK-029"""
    control = face.uv_panel.uv_fit_circle_btn
    control.click()
    assert control.isChecked()
    viewport = face.uv_panel.plot_widget.viewport()
    QTest.keyClick(viewport, Qt.Key_Escape)
    assert not control.isChecked()
    QTest.mouseClick(viewport, Qt.LeftButton, pos=screen_point(face, MARKER_CENTRES_MM[0]))
    assert not marker_circles(face)


def test_fit_marker_uses_the_clicked_location(qtbot, face):
    """MK-029: Fit marker locates a sticker at the chosen map coordinate."""
    center = MARKER_CENTRES_MM[0]
    face.uv_panel.uv_fit_circle_btn.click()
    QTest.mouseClick(face.uv_panel.plot_widget.viewport(), Qt.LeftButton, pos=screen_point(face, center))
    wait_for_result(qtbot, lambda: bool(marker_circles(face)))
    circle, = marker_circles(face)
    np.testing.assert_allclose(circle["center"][:2], center[:2], atol=0.3)


def test_region_fit_adds_a_second_plane(face, qtbot):
    """MK-030"""
    select_region(qtbot, face, (0.0, 30.0, 0.0))
    face.uv_panel.uv_refit_btn.click()
    qtbot.waitUntil(lambda: not (face.window().job_queue.sequence.busy or face.uv_panel.region_fit_pending))
    assert [plane["plane_index"] for plane in face.edits.active_group()["fit"]["planes"]] == [0, 1]


def test_undo_removes_the_plane_added_from_a_region(face, qtbot):
    """MK-020"""
    original, = face.edits.active_group()["fit"]["planes"]
    select_region(qtbot, face, (0.0, 30.0, 0.0))
    face.uv_panel.uv_refit_btn.click()
    qtbot.waitUntil(lambda: not (face.window().job_queue.sequence.busy or face.uv_panel.region_fit_pending))
    assert face.uv_panel.uv_clear_refit_btn.isEnabled()
    face.uv_panel.uv_clear_refit_btn.click()
    restored, = face.edits.active_group()["fit"]["planes"]
    assert restored == original


def test_clear_removes_only_the_region_selection(qtbot, face):
    """MK-031"""
    select_region(qtbot, face, (0.0, 30.0, 0.0))
    before = tuple(face.edits.active_group()["fit"]["planes"])
    face.uv_panel.uv_clear_rect_btn.click()
    assert not face.uv_panel.uv_refit_btn.isEnabled()
    assert tuple(face.edits.active_group()["fit"]["planes"]) == before


def test_modified_drag_enables_face_region_controls(qtbot, face):
    """MK-024"""
    assert not face.uv_panel.fit_region_btn.isEnabled()
    select_region(qtbot, face, (0.0, 30.0, 0.0))
    assert face.uv_panel.uv_refit_btn.isEnabled()
    assert face.uv_panel.uv_clear_rect_btn.isEnabled()


def test_region_excludes_the_other_sticker(face, qtbot):
    """MK-046"""
    select_region(qtbot, face, MARKER_CENTRES_MM[1])
    face.uv_panel.fit_region_btn.click()
    qtbot.waitUntil(lambda: bool(marker_circles(face)))
    circle, = marker_circles(face)
    assert circle["center"][0] > 0
    assert circle["center"][1] > 0


@pytest.fixture
def face_with_circle(qtbot, face):
    select_region(qtbot, face, MARKER_CENTRES_MM[0])
    face.uv_panel.fit_region_btn.click()
    wait_for_result(qtbot, lambda: face.uv_panel.face_markers.rowCount() == 1)
    return face


def test_face_table_selects_the_same_circle_in_the_browser(face_with_circle):
    """MK-032"""
    face = face_with_circle
    face.uv_panel.face_markers.selectRow(0)
    assert face.edits.selected_circle == marker_circles(face)[0]["circle_index"]
    assert face.groups_panel.tree.currentItem().data(0, Qt.UserRole)[0] == "circle"


def test_delete_key_requests_confirmation_for_the_selected_circle(qtbot, face_with_circle, monkeypatch):
    """MK-035"""
    face = face_with_circle
    table = face.uv_panel.face_markers
    selections = []

    def confirm(dialog):
        if isinstance(dialog, QMessageBox):
            selections.append(dialog.text())
            return QMessageBox.Yes
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec", confirm)
    monkeypatch.setattr(QMessageBox, "exec", confirm)
    table.selectRow(0)
    QTest.keyClick(table, Qt.Key_Delete)
    wait_for_result(qtbot, lambda: not marker_circles(face))
    assert selections


def test_selecting_a_group_clears_the_face_target(face):
    """MK-003"""
    group_id = face.edits.active_group_id
    assert face.uv_panel.data is not None
    face.groups_panel.tree.setCurrentItem(tree_row(face.groups_panel.tree, ("group", group_id)))
    assert face.edits.active_group_id == group_id
    assert not face.uv_panel.fit_region_btn.isEnabled()
    assert face.edits.selected_circle is None


def test_display_gear_applies_the_new_bin_on_commit(qtbot, face):
    """MK-023"""
    panel = face.uv_panel
    panel.display_settings.click()
    assert panel.display_settings.popup.isVisible()
    before = face.uv_panel.data["uv"]["bin_mm"]
    panel.uv_bin_mm_spin.setValue(1.75)
    assert face.uv_panel.data["uv"]["bin_mm"] == before
    QTest.keyClick(panel.uv_bin_mm_spin.lineEdit(), Qt.Key_Return)
    wait_for_result(qtbot, lambda: face.uv_panel.data["uv"]["bin_mm"] == pytest.approx(1.75))


def test_map_display_applies_after_an_ongoing_edit(face, qtbot):
    release = Event()
    started = Event()

    def calculate():
        started.set()
        if not release.wait(10):
            raise TimeoutError("test did not release the edit")

    def operation():
        yield calculate

    face.run_mark_operation(operation())
    try:
        qtbot.waitUntil(started.is_set)
        face.uv_panel.uv_range_spin.setValue(850)
        assert face.uv_panel.data["uv"]["vlim_mm"] != 0.85
    finally:
        release.set()

    qtbot.waitUntil(lambda: face.uv_panel.data["uv"]["vlim_mm"] == pytest.approx(0.85))
