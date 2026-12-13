"""The Face controls follow the displayed map and active edit."""

from __future__ import annotations

import numpy as np
import pytest

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLineEdit

from mark_face_testbed import fitted_face
from photo_testbed import make_photo_window, mark_window, photo_window, qapp  # noqa: F401 - fixtures
from window_actions import wait_for_result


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
    assert host.face.displayed_map.uv["vlim_mm"] == 0.8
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

    def circle(index, name, location, sigma):
        return {
            "circle_index": index, "name": name, "center": [1000, *location], "normal": [1, 0, 0],
            "diameter_mm": 20.32, "status": "ok", "n_points": 100,
            "reasons": ["circular_feature"], "feature_quality": {"center_sigma_mm": sigma},
        }

    plane_id = fitted_face(qtbot, host, [
        circle(0, "Low", (40, 45), .004),
        circle(1, "High", (85, 80), .105),
        circle(2, "Missing", (120, 100), None),
    ])
    model = host.window().project_state.mark
    first = model.plane(plane_id)
    model.add_plane(first.indices, fit={"plane": dict(first.fit["plane"]),
                                       "circles": [circle(3, "Other plane", (80, 40), .2)]})
    model.select(plane_id)
    table = face.face_markers
    wait_for_result(qtbot, lambda: table.item(0, 0) is not None and table.item(0, 0).data(Qt.UserRole) is not None,
                    timeout=30_000)
    return host, plane_id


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
    host, plane_id = face_with_named_markers
    table = host.face.face_markers
    _click_marker(host.face, 0)
    scan_row = next(row for row in host.stickers.sticker_panel_rows if row.plane_id == plane_id and row.circle_index == 0)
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
    host, plane_id = face_with_named_markers
    table = host.face.face_markers
    host.browser.plane_tree.edits.delete_circles([(plane_id, 0)])
    assert {table.item(row, 1).text() for row in range(table.rowCount())} == {"High", "Missing"}


@pytest.fixture
def face_with_refittable_region(mark_window, qapp, qtbot):
    page = mark_window.mark_page
    # A perfectly flat lattice collapses the fitter's adaptive threshold.
    points = page.state.full_points.copy()
    points[:1600, 0] += np.random.default_rng(0).normal(0, 0.02, 1600)
    page.browser.cloud.cancel_grid_build()
    page.state.replace_cloud(points, path=page.state.cloud_path)
    circles = [{"circle_index": index, "name": f"S{index}", "center": [1000, 40 + index * 15, 60],
                "normal": [1, 0, 0], "diameter_mm": 20.32, "status": "ok", "n_points": 100, "reasons": ["circular_feature"]} for index in range(4)]
    fitted_face(qtbot, page, circles)
    qtbot.waitUntil(lambda: page.face.face_markers.rowCount() == 4)
    return page.face


def _region_buttons(face):
    return face.fit_region_btn, face.uv_refit_btn, face.uv_clear_rect_btn


@pytest.mark.rendering
def test_region_tools_are_visible_before_a_region_is_selected(face_with_refittable_region):
    face = face_with_refittable_region
    buttons = (*_region_buttons(face), face.uv_clear_refit_btn)
    assert all(button.isVisible() and not button.isEnabled() for button in buttons)
    assert face.controls.region_hint.text() == "region: none · Cmd/Ctrl+drag on the map"


@pytest.fixture
def face_with_selected_region(qtbot, face_with_refittable_region):
    face = face_with_refittable_region
    drag_region(face, (-40, -40), (40, 40))
    qtbot.waitUntil(lambda: face.region_indices() is not None)
    return face


@pytest.mark.rendering
def test_selecting_a_region_enables_its_tools(face_with_selected_region):
    face = face_with_selected_region
    assert all(button.isVisible() and button.isEnabled() for button in _region_buttons(face))
    assert not face.uv_clear_refit_btn.isEnabled()
    assert face.controls.region_hint.text().endswith(" points")


@pytest.fixture
def face_after_region_refit(qtbot, mark_window, face_with_selected_region):
    face = face_with_selected_region
    face.uv_refit_btn.click()
    qtbot.waitUntil(lambda: not mark_window.job_queue.sequence.busy)
    return face


@pytest.mark.rendering
def test_refitting_a_region_preserves_the_plane_markers(face_after_region_refit):
    face = face_after_region_refit
    assert "selection_refit" in face.active_plane_entry()["reasons"]
    assert face.face_markers.rowCount() == 4


@pytest.mark.rendering
def test_clearing_the_region_keeps_undo_available(face_after_region_refit):
    face = face_after_region_refit
    face.uv_clear_rect_btn.click()
    assert all(button.isVisible() and not button.isEnabled() for button in _region_buttons(face))
    assert face.uv_clear_refit_btn.isVisible() and face.uv_clear_refit_btn.isEnabled()


@pytest.mark.rendering
def test_undo_restores_the_original_face(qtbot, face_after_region_refit):
    face = face_after_region_refit
    face.uv_clear_rect_btn.click()
    undo = face.uv_clear_refit_btn
    undo.click()
    assert "selection_refit" not in face.active_plane_entry().get("reasons", ())
    qtbot.waitUntil(lambda: face.has_current_map)
    fit = face.active_plane_entry()
    assert f"base MAD {fit['mad_sigma_mm'] * 1000:.0f} µm" in face.uv_meta_label.text()
    assert face.face_markers.rowCount() == 4
    assert face.region_bounds is None and undo.isVisible() and not undo.isEnabled()


@pytest.mark.rendering
def test_edit_menu_undo_restores_the_region_fit(mark_window, face_after_region_refit):
    face = face_after_region_refit
    assert mark_window.edit_history.action.isEnabled()

    mark_window.edit_history.action.trigger()

    assert "selection_refit" not in face.active_plane_entry().get("reasons", ())
    assert not face.uv_clear_refit_btn.isEnabled()


@pytest.mark.rendering
def test_edit_menu_retires_an_undo_whose_plane_was_deleted(qtbot, mark_window, face_with_selected_region):
    from test_mark_behavior import tree_row

    face = face_with_selected_region
    page = mark_window.mark_page
    model = mark_window.project_state.mark
    fitted = page.edits.active_plane_id
    other = model.add_plane(model.plane(fitted).indices, name="Side")
    tree_row(page.browser.tree, ("plane", other)).setText(0, "Side renamed")
    wait_for_result(qtbot, lambda: model.plane(other).name == "Side renamed")
    model.select(fitted)
    wait_for_result(qtbot, lambda: face.region_indices() is not None)
    face.uv_refit_btn.click()
    wait_for_result(qtbot, lambda: not mark_window.job_queue.sequence.busy)
    assert "selection_refit" in face.active_plane_entry()["reasons"]

    history = mark_window.edit_history
    page.browser.plane_tree.edits.delete_planes([fitted])

    assert history.action.text() == "Undo"
    history.action.trigger()
    assert "can no longer be undone (the plane was deleted)" in mark_window.status_message(workspace="mark")
    assert model.plane(other).name == "Side renamed"
    assert history.action.text() == "Undo Plane name"

    history.action.trigger()

    assert model.plane(other).name == "Side"
    assert mark_window.status_message(workspace="mark") == "Plane name restored"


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


@pytest.mark.rendering
def test_the_summary_uses_the_regional_fit(face_after_region_refit, qtbot):
    face = face_after_region_refit
    qtbot.waitUntil(lambda: face.has_current_map)
    fit = face.active_plane_entry()
    count, mad = fit["n_points"], fit["mad_sigma_mm"] * 1000

    assert f"{count:,} pts · region MAD {mad:.0f} µm" in face.uv_meta_label.text()


@pytest.mark.rendering
def test_the_small_region_warning_names_its_point_population(face_with_refittable_region, mark_window, qtbot):
    face = face_with_refittable_region
    face.show_region((-1., 1., -1., 1.))
    qtbot.waitUntil(lambda: face.region_indices() is not None)
    count = len(face.region_indices())

    face.uv_refit_btn.click()

    assert f"within the residual band ({count:,}; need ≥ 50)" in mark_window.statusBar().currentMessage()
