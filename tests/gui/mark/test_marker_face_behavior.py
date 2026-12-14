"""Detection, manual fitting and editing on the Mark Face dock."""

from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from cloudet.gui.mark.plane_map_cache import PlaneMapCache
from cloudet.gui.window import ProjectWindow
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.settings import CloudetSettings, RegistrationParams, save_settings
from tests.support.mark_face_testbed import (
    RADIUS_MM, STICKERS, marker_circles, open_candidates, screen_point, select_region, sticker_face,
)
from tests.support.window_actions import button, tree_row, wait_for_result


pytestmark = pytest.mark.rendering


@pytest.fixture
def face_window(qtbot, tmp_path):
    points = sticker_face()
    write_ply_xyz(tmp_path / "face.ply", points)
    save_scans(tmp_path, ScanSet([Scan("face", "face.ply", fixed=True, n_points=len(points))]))
    save_settings(tmp_path, CloudetSettings(registration=RegistrationParams(use_edges=False, use_photogrammetry=False)))
    app = QApplication.instance() or QApplication([])
    window = ProjectWindow(tmp_path)
    window.actions.raise_errors = True
    window.show()
    window.toolbar.commands["mark"].trigger()
    mark = window.mark_page
    wait_for_result(qtbot, lambda: mark.state.open_scan == "face" and mark.state.base_display_xyz is not None)
    yield window
    for dialog in window.findChildren(QDialog):
        dialog.close()
    mark.window().project_state.mark.discard_all()
    assert window.close()
    qtbot.waitUntil(lambda: not window.isVisible())
    assert not window.actions.errors


@pytest.fixture
def face(qtbot, face_window):
    mark = face_window.mark_page
    plane = {"normal": [0.0, 0.0, 1.0], "d": 0.0,
             "mad_sigma_mm": 0.015, "threshold_mm": 0.5, "n_points": len(mark.state.full_points), "status": "ok"}
    group = mark.window().project_state.mark.add_plane(np.arange(len(mark.state.full_points)), fit={"plane": plane})
    mark.browser.tree.setCurrentIndex(tree_row(mark.browser.tree, ("plane", group)))
    wait_for_result(qtbot, lambda: mark.face.displayed_map is not None and mark.face.features.feat_detect_btn.isEnabled())
    return mark


def test_detect_shows_selectable_candidates(qtbot, face):
    """MK-026

    Detect opens a selectable candidate table.
    """
    dialog, table = open_candidates(qtbot, face)
    assert table.model().rowCount() == len(STICKERS)
    assert not marker_circles(face)
    table.selectRow(1)
    assert table.currentIndex().row() == 1
    assert dialog.isVisible()


def test_accept_uses_only_checked_candidates(qtbot, face):
    """MK-027"""
    dialog, table = open_candidates(qtbot, face)
    for index in range(table.model().rowCount()):
        table.model().setData(table.model().index(index, 0), Qt.Checked if index == 0 else Qt.Unchecked, Qt.CheckStateRole)
    button(dialog, "Accept checked").click()
    wait_for_result(qtbot, lambda: len(marker_circles(face)) == 1)
    circle, = marker_circles(face)
    assert marker_circles(face)[0] is circle
    assert circle["diameter_mm"] == pytest.approx(2 * RADIUS_MM)
    assert min(np.linalg.norm(np.asarray(circle["center"][:2]) - np.asarray(center[:2]))
               for center in STICKERS) < 0.05


def test_refit_invalidates_candidates(face, qtbot):
    """Accept refuses candidates from a refitted plane."""
    dialog, table = open_candidates(qtbot, face)
    table.model().setData(table.model().index(0, 0), Qt.Checked, Qt.CheckStateRole)
    group = face.edits.active_plane()
    plane = group["fit"]["plane"]
    refitted = {**plane, "d": plane["d"] + 0.02}
    face.window().project_state.mark.update_plane(group["id"], fit={**group["fit"], "plane": refitted})

    button(dialog, "Accept checked").click()

    qtbot.waitUntil(lambda: "detect again" in face.window().status_message(workspace="mark"))
    assert not marker_circles(face)


def test_region_fits_circle(face, qtbot):
    """MK-028

    Fits a circle at the selected region.
    """
    center = STICKERS[0]
    select_region(qtbot, face, center)
    face.face.fit_region_btn.click()
    qtbot.waitUntil(lambda: bool(marker_circles(face)))
    circle, = marker_circles(face)
    np.testing.assert_allclose(circle["center"][:2], center[:2], atol=0.3)
    assert circle["diameter_mm"] == pytest.approx(2 * RADIUS_MM)


def test_escape_cancels_armed_fit(face):
    """MK-029

    Escape cancels a pending marker click.
    """
    control = face.face.uv_fit_circle_btn
    control.click()
    assert control.isChecked()
    viewport = face.face.plots.widget.viewport()
    QTest.keyClick(viewport, Qt.Key_Escape)
    assert not control.isChecked()
    QTest.mouseClick(viewport, Qt.LeftButton, pos=screen_point(face, STICKERS[0]))
    assert not marker_circles(face)


def test_fit_uses_clicked_location(qtbot, face):
    """MK-029: Fit marker locates a sticker at the chosen map coordinate.

    Fit marker uses the clicked location.
    """
    center = STICKERS[0]
    face.face.uv_fit_circle_btn.click()
    QTest.mouseClick(face.face.plots.widget.viewport(), Qt.LeftButton, pos=screen_point(face, center))
    wait_for_result(qtbot, lambda: bool(marker_circles(face)))
    circle, = marker_circles(face)
    np.testing.assert_allclose(circle["center"][:2], center[:2], atol=0.3)


def test_region_replaces_plane_fit(face, qtbot):
    """Region fit replaces the active plane."""
    region = face.edits.active_plane()
    select_region(qtbot, face, (0.0, 30.0, 0.0))
    face.face.uv_refit_btn.click()
    qtbot.waitUntil(lambda: not (face.window().job_queue.sequence.busy or face.face.region_fit_pending))
    assert len(face.edits.planes) == 1
    updated = face.edits.active_plane()
    assert updated["id"] == region["id"]
    assert "selection_refit" in updated["fit"]["plane"]["reasons"]


def test_undo_restores_previous_fit(face, qtbot):
    original = face.edits.active_plane()["fit"]["plane"]
    select_region(qtbot, face, (0.0, 30.0, 0.0))
    face.face.uv_refit_btn.click()
    qtbot.waitUntil(lambda: not (face.window().job_queue.sequence.busy or face.face.region_fit_pending))
    undo = face.window().edit_history.action
    assert undo.isEnabled()
    undo.trigger()
    assert face.edits.active_plane()["fit"]["plane"] is original


def test_clear_keeps_plane_fit(qtbot, face):
    """MK-031

    Clear removes only the region selection.
    """
    select_region(qtbot, face, (0.0, 30.0, 0.0))
    before = face.edits.active_plane()["fit"]["plane"]
    face.face.uv_clear_rect_btn.click()
    assert not face.face.uv_refit_btn.isEnabled()
    assert face.edits.active_plane()["fit"]["plane"] == before


def test_modified_drag_enables_controls(qtbot, face):
    """MK-024

    Modified drag enables face region controls.
    """
    assert not face.face.fit_region_btn.isEnabled()
    select_region(qtbot, face, (0.0, 30.0, 0.0))
    assert face.face.uv_refit_btn.isEnabled()
    assert face.face.uv_clear_rect_btn.isEnabled()


def test_region_excludes_the_other_sticker(face, qtbot):
    """MK-046"""
    select_region(qtbot, face, STICKERS[1])
    face.face.fit_region_btn.click()
    qtbot.waitUntil(lambda: bool(marker_circles(face)))
    circle, = marker_circles(face)
    assert circle["center"][0] > 0
    assert circle["center"][1] > 0


@pytest.fixture
def face_with_circle(qtbot, face):
    select_region(qtbot, face, STICKERS[0])
    face.face.fit_region_btn.click()
    wait_for_result(qtbot, lambda: face.face.face_markers.model().rowCount() == 1)
    return face


def test_face_marker_selects_browser_row(face_with_circle):
    """MK-032"""
    face = face_with_circle
    face.face.face_markers.selectRow(0)
    assert face.edits.selected_circle == marker_circles(face)[0]["circle_index"]
    assert face.browser.tree.currentIndex().data(Qt.UserRole) == (
        "sticker", face.state.open_scan, face.edits.active_plane_id, face.edits.selected_circle,
    )


def test_delete_key_confirms_marker(qtbot, face_with_circle, monkeypatch):
    """MK-035"""
    face = face_with_circle
    table = face.face.face_markers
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


@pytest.mark.parametrize("method", ["button", "Backspace"])
def test_deleting_marker_keeps_plane(qtbot, face_with_circle, monkeypatch, method):
    page = face_with_circle
    tree = page.browser.tree
    model = page.window().project_state.mark
    plane_id = page.edits.active_plane_id
    circle, = marker_circles(page)
    plane = tree_row(tree, ("plane", plane_id))
    tree.expand(plane)
    tree.setCurrentIndex(tree.model().index(0, 0, plane))
    prompts = []

    def confirm(dialog):
        prompts.append(dialog.text())
        return QMessageBox.Yes

    monkeypatch.setattr(page.window().dialogs, "run", confirm)
    if method == "button":
        page.browser.delete_btn.click()
    else:
        tree.setFocus()
        QTest.keyClick(tree, Qt.Key_Backspace)

    wait_for_result(qtbot, lambda: model.plane(plane_id).entity("circle", circle["circle_index"]) is None)
    assert len(model.planes()) == 1
    assert prompts and prompts[0].startswith("Delete ")


def test_choosing_plane_clears_marker_focus(face):
    """MK-003

    Selecting a group clears the face target.
    """
    plane_id = face.edits.active_plane_id
    assert face.face.displayed_map is not None
    face.browser.tree.setCurrentIndex(tree_row(face.browser.tree, ("plane", plane_id)))
    assert face.edits.active_plane_id == plane_id
    assert not face.face.fit_region_btn.isEnabled()
    assert face.edits.selected_circle is None


def test_gear_applies_bin_on_commit(qtbot, face):
    """MK-023

    Display gear applies the new bin on commit.
    """
    panel = face.face
    panel.display_settings.click()
    assert panel.display_settings.popup.isVisible()
    before = face.face.displayed_map.uv["bin_mm"]
    panel.uv_bin_mm_spin.setValue(1.75)
    assert face.face.displayed_map.uv["bin_mm"] == before
    QTest.keyClick(panel.uv_bin_mm_spin.lineEdit(), Qt.Key_Return)
    wait_for_result(qtbot, lambda: face.face.displayed_map.uv["bin_mm"] == pytest.approx(1.75))


def test_display_waits_for_current_edit(face, qtbot):
    """Map display applies after an ongoing edit."""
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
        face.face.uv_range_spin.setValue(850)
        assert face.face.displayed_map.uv["vlim_mm"] != 0.85
    finally:
        release.set()

    qtbot.waitUntil(lambda: face.face.displayed_map.uv["vlim_mm"] == pytest.approx(0.85))


@pytest.fixture
def region_count(face, qtbot, monkeypatch):
    started, finish = Event(), Event()
    region_request = PlaneMapCache.region_request
    failures = []

    def request(cache, *args):
        calculate = region_request(cache, *args)

        def controlled_count():
            started.set()
            if not finish.wait(10):
                raise TimeoutError("the test did not release the region count")
            if failures:
                raise RuntimeError(failures[0])
            return calculate()

        return controlled_count

    face.stickers.save_all_scans()
    monkeypatch.setattr(PlaneMapCache, "region_request", request)
    try:
        select_region(qtbot, face, STICKERS[0])
        qtbot.waitUntil(started.is_set)
        yield finish, failures
    finally:
        finish.set()


def test_queued_fit_keeps_workspace(face, region_count):
    window = face.window()
    face.face.fit_region_btn.click()
    window.toolbar.commands["register"].trigger()
    assert window.workspace == "mark"
    assert "region fit" in window.status_message(workspace="mark")


def test_count_allows_switch(face, region_count):
    window = face.window()
    window.toolbar.commands["register"].trigger()
    assert window.workspace == "register"


@pytest.mark.parametrize("failure", [False, True], ids=["completed", "failed"])
def test_finished_fit_allows_switch(face, qtbot, region_count, failure, ui_errors):
    finish, failures = region_count
    window = face.window()
    if failure:
        failures.append("could not count points")
    face.face.fit_region_btn.click()
    finish.set()
    if failure:
        qtbot.waitUntil(lambda: "could not count points" in window.status_message(workspace="mark"))
        ui_errors.expect("face region", RuntimeError)
    else:
        qtbot.waitUntil(lambda: bool(marker_circles(face)))
        face.stickers.save_all_scans()
    window.toolbar.commands["register"].trigger()
    assert window.workspace == "register"
