"""New Face controls use the legacy map and editing paths."""

from __future__ import annotations

import numpy as np
import pytest

from test_newgui import _photo_project, _wait, qapp  # noqa: F401 - fixture


def delete_window(window):
    from PySide6.QtCore import QCoreApplication, QEvent

    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.DeferredDelete)


@pytest.fixture
def window(qapp, tmp_path):
    from cloudet.app2.window import NewWindow

    win = NewWindow(_photo_project(tmp_path))
    win.raise_errors = True
    yield win
    win.close()
    delete_window(win)


@pytest.fixture
def mark_window(window, qapp):
    window.show()
    window.set_workspace("mark")
    qapp.processEvents()
    yield window
    window.mark_host.model.discard_all()


def fitted_face(host, circles=()):
    plane = {"plane_index": 0, "normal": [1., 0., 0.], "d": -1000., "mad_sigma_mm": 0.01,
             "threshold_mm": 0.5, "status": "ok", "n_points": 1600}
    gid = host.model.add_group(np.arange(1600), fit={"planes": [plane], "circles": list(circles)})
    host.model.select(gid, "plane", 0)
    host.uv_panel.run_pending_uv()
    return gid


def test_display_gear_commits_bin_once_and_matches_legacy_map(mark_window, qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from cloudet.ui.main_window import CloudetAppWindow

    host = mark_window.mark_host
    fitted_face(host)
    face = host.uv_panel
    gear = face.display_settings
    sizes = []
    apply = face._apply_uv_display_settings

    def apply_display():
        sizes.append((face._uv_bin_mm_value(), face.uv_range_spin.value()))
        apply()

    monkeypatch.setattr(face, "_apply_uv_display_settings", apply_display)
    gear.click()
    assert gear.popup.isVisible()
    face.uv_bin_mm_spin.setValue(1.25)
    face.uv_bin_mm_spin.setValue(2.0)
    face.uv_range_spin.setValue(800)
    qapp.processEvents()
    assert sizes == [(0.5, 800)]
    assert tuple(face._uv_img.getLevels()) == (-800, 800)
    QTest.keyClick(face.uv_bin_mm_spin.lineEdit(), Qt.Key_Return)
    qapp.processEvents()
    assert sizes[-1] == (2.0, 800) and len(sizes) == 2
    face.uv_bin_mm_spin.setValue(2.75)
    face.uv_bin_mm_spin.setValue(3.0)
    QTest.mouseClick(gear.popup, Qt.LeftButton, pos=QPoint(-4, -4))
    qapp.processEvents()
    assert not gear.popup.isVisible() and sizes[-1] == (3.0, 800) and len(sizes) == 3
    gear.click()
    gear.click()
    qapp.processEvents()
    assert not gear.popup.isVisible() and len(sizes) == 3

    old = CloudetAppWindow(_photo_project(tmp_path / "old"))
    try:
        fitted_face(old)
        old.uv_panel.uv_bin_mm_spin.setValue(3.0)
        old.uv_panel.uv_range_spin.setValue(800)
        old.uv_panel.uv_apply_display_btn.click()
        new_view, old_view = host._uv_view, old._uv_view
        for key in ("mean", "counts", "u_edges", "v_edges", "vlim_mm", "map_band_mm", "bin_mm"):
            np.testing.assert_array_equal(new_view["uv"][key], old_view["uv"][key])
        for key in ("counts", "edges_mm"):
            np.testing.assert_array_equal(new_view["hist"][key], old_view["hist"][key])
    finally:
        old.model.discard_all()
        old.close()
        delete_window(old)
        qapp.processEvents()


def map_pos(panel, u, v):
    from PySide6.QtCore import QPointF

    view = panel.win._uv_plot.getViewBox()
    return panel._uv_glw.mapFromScene(view.mapViewToScene(QPointF(u, v)))


def drag_region(panel, start, end):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    viewport = panel._uv_glw.viewport()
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


def test_face_markers_sort_select_and_follow_edits(mark_window, qapp, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QLineEdit

    host = mark_window.mark_host
    face = host.uv_panel

    def circle(i, name, location, sigma, *, plane=0):
        return {"circle_index": i, "name": name, "center": [1000, *location], "normal": [1, 0, 0],
                "diameter_mm": 20.32, "status": "ok", "n_points": 100, "support_plane_index": plane,
                "reasons": ["circular_feature"], "feature_quality": {"center_sigma_mm": sigma}}

    gid = fitted_face(host, [circle(0, "Low", (40, 45), .004), circle(1, "High", (85, 80), .105),
                             circle(2, "Missing", (120, 100), None), circle(3, "Other face", (80, 40), .2, plane=1)])
    qapp.processEvents()
    table = face.face_markers
    table.sortItems(2, Qt.DescendingOrder)
    assert [table.item(i, 2).text() for i in range(table.rowCount())] == ["105", "< 10", "—"]
    assert table.item(0, 3).text() == "Warning" and table.item(0, 3).toolTip()
    table.selectRow(0)
    assert (host._tree_focus, host._active_circle_index) == ("circle", 1)
    marker = next(m for m in table.markers if m.index == 0)
    QTest.mouseClick(face._uv_glw.viewport(), Qt.LeftButton, pos=map_pos(face, marker.u, marker.v))
    assert host._active_circle_index == 0 and table.highlight.isVisible()
    assert table.item(table.currentRow(), 0).text() == "Low"

    calls = []
    monkeypatch.setattr(face, "_fit_marker_at_click", lambda u, v: calls.append((u, v)))
    face.uv_fit_circle_btn.click()
    QTest.mouseClick(face._uv_glw.viewport(), Qt.LeftButton, pos=map_pos(face, marker.u, marker.v))
    assert len(calls) == 1 and not face.uv_fit_circle_btn.isChecked()

    scan_rows = host.scans_panel._mk_rows[0]
    next(r for r in scan_rows if r.group_id == gid and r.circle_index == 0).export_name = "Saved name"
    face.refresh_markers()
    assert table.item(table.currentRow(), 0).text() == "Low → Saved name"
    table.editItem(table.item(table.currentRow(), 0))
    edit = table.findChild(QLineEdit)
    assert edit.text() == "Low"
    edit.setText("Renamed")
    QTest.keyClick(edit, Qt.Key_Return)
    _wait(qapp, lambda: table.item(table.currentRow(), 0).text() == "Renamed", timeout=2)
    host.groups_panel._delete_circles([(gid, 0)])
    assert {table.item(i, 0).text() for i in range(table.rowCount())} == {"High", "Missing"}


def test_region_drag_opens_refit_without_scrolling_the_map(mark_window, qapp):
    face = mark_window.mark_host.uv_panel
    fitted_face(mark_window.mark_host)
    qapp.processEvents()
    assert not face.refit_card.isChecked()
    drag_region(face, (-25, -25), (25, 25))
    assert face.refit_card.isChecked() and face.uv_refit_btn.isEnabled()
    face.uv_clear_rect_btn.click()
    assert not face.refit_card.isChecked() and not face.uv_refit_btn.isEnabled()


def test_review_display_gears_keep_controls_live_when_the_dock_moves(window, qapp):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    window.show()
    window.dockset.raise_("review")
    qapp.processEvents()
    review = window.face_review.review
    for gear in (review.map_settings, review.section_settings, review.zoom_settings):
        gear.click()
        assert gear.popup.isVisible()
        QTest.mouseClick(gear.popup, Qt.LeftButton, pos=QPoint(-4, -4))
        assert not gear.popup.isVisible()

    review.map_settings.click()
    review.map_combo.setCurrentIndex(review.map_combo.findData("gaps"))
    assert review.map_mode == "gaps"
    window.review_dock.setFloating(True)
    qapp.processEvents()
    assert not review.map_settings.popup.isVisible()
    review.section_settings.click()
    review.band_spin.setValue(2.5)
    review.smooth_spin.setValue(8.)
    assert (review.band_mm, review.smooth_mm) == (2.5, 8.)
    window.review_dock.setFloating(False)
    window.addDockWidget(Qt.RightDockWidgetArea, window.review_dock)
    qapp.processEvents()
    assert not review.section_settings.popup.isVisible()
    review.zoom_settings.click()
    review.k_combo.setCurrentIndex(0)
    assert review.k == review.k_combo.currentData()
    review.zoom_settings.click()
    assert not review.zoom_settings.popup.isVisible()
    assert not window.review_dock.close()


def test_long_review_heading_leaves_room_for_plots_in_a_narrow_dock(window, qapp):
    from PySide6.QtCore import QPoint, QRect, Qt
    from PySide6.QtTest import QTest

    window.show()
    window.dockset.raise_("review")
    dock = window.review_dock
    view = window.face_review
    view._heading = "face A of 8–11 · ICP only = this overlap’s ICP (all its points) · d over the whole face"
    window.addDockWidget(Qt.RightDockWidgetArea, dock)
    window.resizeDocks([dock], [275], Qt.Horizontal)
    QTest.qWait(350)
    qapp.processEvents()
    view._update_heading()
    assert view.head.text().startswith("face A") and "…" in view.head.text()
    for plot in (view.review.zoom, view.review.proj_plot, view.review.section_plot, view.review.vsection_plot):
        assert dock.rect().contains(QRect(plot.mapTo(dock, QPoint()), plot.size()))


def test_mark_3d_gear_applies_only_point_sizes(mark_window, qapp):
    host = mark_window.mark_host
    settings = host.settings_panel
    old_detection = host.settings.detection
    old_size = settings.s_ptsize.value()
    settings.s_radius.setValue(settings.s_radius.value() + 1.)
    settings.plot_settings.click()
    assert settings.plot_settings.popup.isVisible()
    assert settings.plot_settings.popup.isAncestorOf(settings.s_ptsize)
    assert host.groups_dock.isAncestorOf(settings.s_radius)
    settings.s_ptsize.setValue(old_size + .5)
    qapp.processEvents()
    assert host.settings.detection == old_detection
    assert host.settings.view.base_point_size == settings._read_form_view().base_point_size == old_size + .5
    mark_window.set_workspace("register")
    assert not settings.plot_settings.popup.isVisible()
