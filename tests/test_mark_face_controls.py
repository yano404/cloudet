"""The Face controls follow the displayed map and active edit."""

from __future__ import annotations

import numpy as np
import pytest

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLineEdit

from photo_testbed import make_photo_window, mark_window, photo_window, qapp  # noqa: F401 - fixtures
from window_actions import wait_for_result


def fitted_face(qtbot, host, circles=()):
    plane = {"plane_index": 0, "normal": [1., 0., 0.], "d": -1000., "mad_sigma_mm": 0.01,
             "threshold_mm": 0.5, "status": "ok", "n_points": 1600}
    gid = host.window().project_state.mark.add_group(np.arange(1600), fit={"planes": [plane], "circles": list(circles)})
    host.window().project_state.mark.select(gid, "plane", 0)
    host.face.run_pending_uv()
    wait_for_result(qtbot, lambda: host.face.has_current_map, timeout=30_000)
    return gid


@pytest.mark.rendering
def test_display_gear_commits_bin_once(mark_window, qapp, qtbot):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    host = mark_window.mark_page
    fitted_face(qtbot, host)
    face = host.face
    gear = face.display_settings
    sizes = []
    def observe(message):
        if message.startswith("display updated:"):
            sizes.append((face.display_values().bin_mm, face.uv_range_spin.value()))

    host.window().statusBar().messageChanged.connect(observe)
    gear.click()
    assert gear.popup.isVisible()
    face.uv_bin_mm_spin.setValue(1.25)
    face.uv_bin_mm_spin.setValue(2.0)
    face.uv_range_spin.setValue(800)
    qtbot.waitUntil(lambda: len(sizes) == 1)
    assert sizes == [(0.5, 800)]
    assert host.face.data["uv"]["vlim_mm"] == 0.8
    QTest.keyClick(face.uv_bin_mm_spin.lineEdit(), Qt.Key_Return)
    qtbot.waitUntil(lambda: len(sizes) == 2)
    assert sizes[-1] == (2.0, 800) and len(sizes) == 2
    face.uv_bin_mm_spin.setValue(2.75)
    face.uv_bin_mm_spin.setValue(3.0)
    QTest.mouseClick(gear.popup, Qt.LeftButton, pos=QPoint(-4, -4))
    qtbot.waitUntil(lambda: len(sizes) == 3)
    assert not gear.popup.isVisible() and sizes[-1] == (3.0, 800) and len(sizes) == 3
    gear.click()
    gear.click()
    qtbot.waitUntil(lambda: not gear.popup.isVisible() and len(sizes) == 3)
    assert not gear.popup.isVisible() and len(sizes) == 3


def map_pos(panel, u, v):
    from PySide6.QtCore import QPointF

    view = panel.map_plot.getViewBox()
    return panel.plot_widget.mapFromScene(view.mapViewToScene(QPointF(u, v)))


def drag_region(panel, start, end):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    viewport = panel.plot_widget.viewport()
    a, b = map_pos(panel, *start), map_pos(panel, *end)
    for kind, point, button, pressed in (
        (QEvent.MouseButtonPress, a, Qt.LeftButton, Qt.LeftButton),
        (QEvent.MouseMove, (a + b) / 2, Qt.NoButton, Qt.LeftButton),
        (QEvent.MouseMove, b, Qt.NoButton, Qt.LeftButton),
        (QEvent.MouseButtonRelease, b, Qt.LeftButton, Qt.NoButton),
    ):
        event = QMouseEvent(kind, QPointF(point), QPointF(viewport.mapToGlobal(point)),
                            button, pressed, Qt.ControlModifier)
        QApplication.sendEvent(viewport, event)


@pytest.fixture
def face_with_named_markers(mark_window, qapp, qtbot):
    host = mark_window.mark_page
    face = host.face

    def circle(index, name, location, sigma, *, plane=0):
        return {
            "circle_index": index, "name": name, "center": [1000, *location], "normal": [1, 0, 0],
            "diameter_mm": 20.32, "status": "ok", "n_points": 100, "support_plane_index": plane,
            "reasons": ["circular_feature"], "feature_quality": {"center_sigma_mm": sigma},
        }

    group_id = fitted_face(qtbot, host, [
        circle(0, "Low", (40, 45), .004),
        circle(1, "High", (85, 80), .105),
        circle(2, "Missing", (120, 100), None),
        circle(3, "Other face", (80, 40), .2, plane=1),
    ])
    table = face.face_markers
    wait_for_result(qtbot, lambda: table.item(0, 0) is not None and table.item(0, 0).data(Qt.UserRole) is not None,
                    timeout=30_000)
    return host, group_id


def _marker_row(table, name):
    return next(row for row in range(table.rowCount()) if table.item(row, 1).text() == name)


def _click_marker(face, index):
    marker = next(marker for marker in face.face_markers.markers if marker.index == index)
    QTest.mouseClick(face.plot_widget.viewport(), Qt.LeftButton, pos=map_pos(face, marker.u, marker.v))


@pytest.mark.rendering
def test_marker_rows_sort_by_their_quality_key(face_with_named_markers):
    host, _ = face_with_named_markers
    table = host.face.face_markers
    table.sortItems(0, Qt.AscendingOrder)
    keys = [table.item(row, 0).key for row in range(table.rowCount())]
    assert keys == sorted(keys)


@pytest.mark.rendering
def test_marker_row_explains_its_uncertainty_warning(face_with_named_markers):
    host, _ = face_with_named_markers
    table = host.face.face_markers
    row = _marker_row(table, "High")
    assert "105 µm" in table.item(row, 0).toolTip()
    assert table.item(row, 3).text() == "Warning" and table.item(row, 3).toolTip()


@pytest.mark.rendering
def test_selecting_a_row_focuses_its_circle(face_with_named_markers):
    host, _ = face_with_named_markers
    table = host.face.face_markers
    table.selectRow(_marker_row(table, "High"))
    assert (host.edits.focus_kind, host.edits.circle_index) == ("circle", 1)


@pytest.mark.rendering
def test_clicking_the_marker_highlights_its_row(face_with_named_markers):
    host, _ = face_with_named_markers
    table = host.face.face_markers
    table.selectRow(_marker_row(table, "High"))
    _click_marker(host.face, 0)
    assert host.edits.circle_index == 0 and table.highlight.isVisible()
    assert table.item(table.currentRow(), 1).text() == "Low"


@pytest.mark.rendering
def test_click_in_fit_mode_fits_once(qtbot, monkeypatch, face_with_named_markers):
    host, _ = face_with_named_markers
    face = host.face
    calls = []

    def observe_fit(u, v):
        calls.append((u, v))
        yield lambda: None

    monkeypatch.setattr(face.edits, "fit_clicked_marker", observe_fit)
    face.uv_fit_circle_btn.click()
    _click_marker(face, 0)
    qtbot.waitUntil(lambda: not host.window().job_queue.sequence.busy)
    assert len(calls) == 1 and not face.uv_fit_circle_btn.isChecked()


@pytest.fixture
def marker_with_an_export_name(face_with_named_markers):
    host, group_id = face_with_named_markers
    table = host.face.face_markers
    _click_marker(host.face, 0)
    scan_row = next(row for row in host.stickers.marker_rows if row.group_id == group_id and row.circle_index == 0)
    scan_row.export_name = "Saved name"
    host.face.refresh_markers()
    return table


@pytest.mark.rendering
def test_marker_row_shows_its_different_export_name(marker_with_an_export_name):
    table = marker_with_an_export_name
    assert table.item(table.currentRow(), 1).text() == "Low → Saved name"


@pytest.mark.rendering
def test_editing_a_marker_changes_its_own_name(qtbot, marker_with_an_export_name):
    table = marker_with_an_export_name
    table.editItem(table.item(table.currentRow(), 1))
    editor = table.findChild(QLineEdit)
    assert editor.text() == "Low"
    editor.setText("Renamed")
    QTest.keyClick(editor, Qt.Key_Return)
    wait_for_result(qtbot, lambda: table.item(table.currentRow(), 1).text() == "Renamed", timeout=30_000)


@pytest.mark.rendering
def test_removing_a_circle_updates_the_face_table(face_with_named_markers):
    host, group_id = face_with_named_markers
    table = host.face.face_markers
    host.browser.groups.delete_circles([(group_id, 0)])
    assert {table.item(row, 1).text() for row in range(table.rowCount())} == {"High", "Missing"}


@pytest.mark.rendering
def test_region_controls_stay_visible_and_follow_the_selection(mark_window, qapp, qtbot):
    host = mark_window.mark_page
    # A perfectly flat lattice collapses the legacy fitter's adaptive threshold.
    points = host.state.full_points.copy()
    points[:1600, 0] += np.random.default_rng(0).normal(0, 0.02, 1600)
    host.browser.cloud.cancel_grid_build()
    host.state.replace_cloud(points, path=host.state.cloud_path)
    face = host.face
    circles = [{"circle_index": i, "name": f"S{i}", "center": [1000, 40 + i * 15, 60],
                "normal": [1, 0, 0], "diameter_mm": 20.32, "status": "ok", "n_points": 100,
                "support_plane_index": 0, "reasons": ["circular_feature"]} for i in range(4)]
    fitted_face(qtbot, host, circles)
    table = face.face_markers
    qtbot.waitUntil(lambda: table.rowCount() == 4)
    assert table.rowCount() == 4
    region_buttons = (face.fit_region_btn, face.uv_refit_btn, face.uv_clear_rect_btn)
    undo = face.uv_clear_refit_btn
    assert all(button.isVisible() and not button.isEnabled() for button in (*region_buttons, undo))
    assert face.controls.region_hint.text() == "region: none · Cmd/Ctrl+drag on the map"
    drag_region(face, (-40, -40), (40, 40))
    assert all(button.isVisible() and button.isEnabled() for button in region_buttons)
    qtbot.waitUntil(lambda: face.region_indices() is not None)
    assert not undo.isEnabled() and face.controls.region_hint.text().endswith(" points")
    face.uv_refit_btn.click()
    qtbot.waitUntil(lambda: not host.window().job_queue.sequence.busy)
    assert host_plane_indices(face) == [0, 1]
    assert table.rowCount() == 0
    face.uv_clear_rect_btn.click()
    assert all(button.isVisible() and not button.isEnabled() for button in region_buttons)
    assert undo.isVisible() and undo.isEnabled()
    undo.click()
    assert host_plane_indices(face) == [0]
    qtbot.waitUntil(lambda: face.has_current_map)
    assert table.rowCount() == 4
    assert face.region_bounds is None and undo.isVisible() and not undo.isEnabled()


def host_plane_indices(face):
    return [p["plane_index"] for p in face.page.edits.active_group()["fit"]["planes"]]


@pytest.mark.rendering
def test_review_display_gears_keep_controls_live_when_the_dock_moves(qtbot, photo_window, qapp):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    photo_window.show()
    photo_window.dockset.raise_("review")
    qtbot.waitUntil(photo_window.register_panes.review_dock.isVisible)
    review = photo_window.register_panes.face_review.review
    for gear in (review.map_settings, review.section_settings, review.zoom_settings):
        gear.click()
        assert gear.popup.isVisible()
        QTest.mouseClick(gear.popup, Qt.LeftButton, pos=QPoint(-4, -4))
        assert not gear.popup.isVisible()

    review.map_settings.click()
    review.map_combo.setCurrentIndex(review.map_combo.findData("gaps"))
    assert review.map_mode == "gaps"
    photo_window.register_panes.review_dock.setFloating(True)
    qtbot.waitUntil(lambda: not review.map_settings.popup.isVisible())
    assert not review.map_settings.popup.isVisible()
    review.section_settings.click()
    review.band_spin.setValue(2.5)
    review.smooth_spin.setValue(8.)
    assert (review.band_mm, review.smooth_mm) == (2.5, 8.)
    photo_window.register_panes.review_dock.setFloating(False)
    photo_window.addDockWidget(Qt.RightDockWidgetArea, photo_window.register_panes.review_dock)
    qtbot.waitUntil(lambda: not review.section_settings.popup.isVisible())
    assert not review.section_settings.popup.isVisible()
    review.zoom_settings.click()
    review.k_combo.setCurrentIndex(0)
    assert review.k == review.k_combo.currentData()
    review.zoom_settings.click()
    assert not review.zoom_settings.popup.isVisible()
    assert photo_window.register_panes.review_dock.close()


@pytest.mark.rendering
def test_long_review_heading_leaves_room_for_plots_in_a_narrow_dock(qtbot, photo_window, qapp):
    from PySide6.QtCore import QPoint, QRect, Qt

    photo_window.show()
    photo_window.dockset.raise_("review")
    dock = photo_window.register_panes.review_dock
    view = photo_window.register_panes.face_review
    view._heading = "face A of 8–11 · ICP only = this overlap’s ICP (all its points) · d over the whole face"
    photo_window.addDockWidget(Qt.RightDockWidgetArea, dock)
    photo_window.resizeDocks([dock], [275], Qt.Horizontal)
    def plots_fit():
        return all(dock.rect().contains(QRect(plot.mapTo(dock, QPoint()), plot.size()))
                   for plot in (view.review.zoom, view.review.proj_plot, view.review.section_plot,
                                view.review.vsection_plot))

    qtbot.waitUntil(plots_fit)
    view._update_heading()
    assert view.head.text().startswith("face A") and "…" in view.head.text()
    for plot in (view.review.zoom, view.review.proj_plot, view.review.section_plot, view.review.vsection_plot):
        assert dock.rect().contains(QRect(plot.mapTo(dock, QPoint()), plot.size()))


@pytest.mark.rendering
def test_mark_3d_gear_applies_only_point_sizes(qtbot, mark_window, qapp):
    host = mark_window.mark_page
    settings = host.settings_panel
    old_detection = host.state.settings.detection
    editor = host.point_sizes.editors["base_point_size"]
    old_size = editor.value()
    settings.s_radius.setValue(settings.s_radius.value() + 1.)
    host.plot_settings.click()
    assert host.plot_settings.popup.isVisible()
    assert host.plot_settings.popup.isAncestorOf(editor)
    assert host.browser.dock.isAncestorOf(settings.s_radius)
    editor.setValue(old_size + .5)
    qtbot.waitUntil(lambda: not host.window().job_queue.sequence.busy)
    assert host.state.settings.detection == old_detection
    assert host.state.view_settings.base_point_size == old_size + .5
    mark_window.set_workspace("register")
    assert not host.plot_settings.popup.isVisible()


def test_view_sectors_keep_the_map_directions():
    from cloudet.mark.marker_views import direction_counts

    distance, angle = np.meshgrid([0.65, 0.75, 0.85, 0.95], np.deg2rad(np.arange(-172.5, 180, 15)))
    # A gap toward negative u is missing on the left of both the map and the drawing.
    keep = np.cos(angle) > 0
    counts = direction_counts(distance[keep], angle[keep], 0.6, 1.0)
    assert counts == (0,) * 6 + (4,) * 12 + (0,) * 6


@pytest.mark.rendering
def test_marker_views_drop_the_previous_face_and_reuse_the_current_result(mark_window, qapp, qtbot, monkeypatch):
    from threading import Event

    from PySide6.QtCore import Qt

    from cloudet.gui.mark import face_markers

    host = mark_window.mark_page
    table = host.face.face_markers
    first, second = fitted_face(qtbot, host), fitted_face(qtbot, host)
    messages = []
    host.window().statusBar().messageChanged.connect(messages.append)
    started = [Event(), Event()]
    release = [Event(), Event()]
    calls = []

    def compute(request, cancelled):
        call = len(calls)
        calls.append(request.markers[0].name)
        started[call].set()
        assert release[call].wait(5)
        return {0: ((call + 1,) * 24, (0,) * 24)}

    def put_marker(gid, name):
        circle = {"circle_index": 0, "name": name, "center": [1000, 40, 60], "normal": [1, 0, 0],
                  "diameter_mm": 20.32, "reasons": ["circular_feature"], "support_plane_index": 0}
        fit = dict(host.window().project_state.mark.group(gid).fit)
        fit["circles"] = [circle]
        host.window().project_state.mark.update_group(gid, fit=fit)

    monkeypatch.setattr(face_markers, "_compute_views", compute)
    try:
        host.window().project_state.mark.select(first, "plane", 0)
        put_marker(first, "FIRST")
        wait_for_result(qtbot, started[0].is_set, timeout=30_000)
        assert "Calculating marker views …" in messages
        host.window().project_state.mark.select(second, "plane", 0)
        put_marker(second, "SECOND")
        qtbot.waitUntil(lambda: host.face.has_current_map and table.rowCount() == 1)
        assert table.item(0, 1).text() == "SECOND"
        assert table.item(0, 0).data(Qt.UserRole) is None
        release[0].set()
        wait_for_result(qtbot, started[1].is_set, timeout=30_000)
        assert table.item(0, 0).data(Qt.UserRole) is None
        release[1].set()
        wait_for_result(qtbot, lambda: table.item(0, 0) is not None and table.item(0, 0).data(Qt.UserRole) is not None, timeout=30_000)
        assert "Marker views ready" in messages
        assert table.item(0, 0).data(Qt.UserRole)[0] == (2,) * 24
        # A new basis dictionary with equal contents and a new name reuse the same calculation.
        slot = host.edits.aux(host.face.active_plane_entry())
        slot["uv_basis"] = dict(slot["uv_basis"])
        put_marker(second, "RENAMED")
        assert table.item(0, 0).data(Qt.UserRole)[0] == (2,) * 24
        assert table.item(0, 1).text() == "RENAMED" and calls == ["FIRST", "SECOND"]
    finally:
        for done in release:
            done.set()


@pytest.mark.rendering
def test_face_marker_delete_keeps_batch_selection_and_the_scan_dirty(qtbot, mark_window, qapp, monkeypatch):
    from PySide6.QtCore import QItemSelectionModel, Qt
    from PySide6.QtGui import QContextMenuEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox, QMenu

    host = mark_window.mark_page
    face = host.face
    circles = [{"circle_index": i, "name": f"S{i}", "center": [1000, 40 + 15 * i, 60],
                "normal": [1, 0, 0], "diameter_mm": 20.32, "status": "ok", "n_points": 100,
                "support_plane_index": 0, "reasons": ["circular_feature"]} for i in range(4)]
    gid = fitted_face(qtbot, host, circles)
    host.window().project_state.mark.save_all()
    table = face.face_markers
    qtbot.waitUntil(lambda: table.rowCount() == len(circles))

    prompts = []

    def answer(box):
        prompts.append(box.text())
        return QMessageBox.Cancel if len(prompts) == 1 else QMessageBox.Yes

    monkeypatch.setattr(mark_window.dialogs, "run", answer)
    table.setFocus()
    table.selectRow(0)
    QTest.keyClick(table, Qt.Key_Backspace)
    assert prompts == ["Delete S0?"] and table.rowCount() == 4
    QTest.keyClick(table, Qt.Key_Delete)
    assert prompts == ["Delete S0?", "Delete S0?"] and table.rowCount() == 3

    table.selectRow(0)
    table.selectionModel().select(table.model().index(1, 1), QItemSelectionModel.Select | QItemSelectionModel.Rows)
    assert len(table.selectionModel().selectedRows(1)) == 2

    pos = table.visualItemRect(table.item(1, 1)).center()
    context = QContextMenuEvent(QContextMenuEvent.Mouse, pos, table.viewport().mapToGlobal(pos))
    qapp.sendEvent(table.viewport(), context)
    menu = qapp.activePopupWidget()
    assert isinstance(menu, QMenu)
    assert [action.text() for action in menu.actions()] == ["Delete marker"]
    QTest.mouseClick(menu, Qt.LeftButton, pos=menu.actionGeometry(menu.actions()[0]).center())
    qtbot.waitUntil(lambda: len(prompts) == 3)
    assert len(prompts) == 3 and prompts[-1].startswith("Delete 2 markers?")
    assert [c["name"] for c in host.edits.get_group(gid)["fit"]["circles"]] == ["S3"]
    scan_rows = host.stickers.marker_rows
    assert {row.name for row in scan_rows if row.scan == "scan_1" and row.group_id == gid} == {"S3"}
    assert host.scans.has_dirty_groups()
    host.scans.open_cloud_now("scan_2")
    host.scans.open_cloud_now("scan_1")
    assert [c["name"] for c in host.edits.get_group(gid)["fit"]["circles"]] == ["S3"]
    assert host.scans.has_dirty_groups()
