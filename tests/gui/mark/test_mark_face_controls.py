"""The Face controls follow the displayed map and active edit."""

from __future__ import annotations

import numpy as np
import pytest

from PySide6.QtCore import QEvent, QItemSelectionModel, QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

from cloudet.gui.project_selection import CircleKey, PlaneKey
from cloudet.gui.common.record_items import SORT_ROLE
from cloudet.gui.mark.marker_view_glyphs import BANDS_ROLE
from tests.support.mark_face_testbed import fitted_face
from tests.support.photo_testbed import make_photo_window, mark_window, photo_window, qapp  # noqa: F401 - fixtures
from tests.support.window_actions import tree_row, wait_for_result


@pytest.mark.rendering
def test_display_gear_commits_bin_once(mark_window, qapp, qtbot):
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
    view = panel.plots.map.getViewBox()
    return panel.plots.widget.mapFromScene(view.mapViewToScene(QPointF(u, v)))


def drag_region(panel, start, end):
    viewport = panel.plots.widget.viewport()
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
    wait_for_result(qtbot, lambda: table.model().index(0, 0).data(BANDS_ROLE) is not None,
                    timeout=30_000)
    return host, plane_id


def _marker_row(table, name):
    return next(row for row in range(table.model().rowCount()) if table.model().index(row, 1).data() == name)


def _click_marker(face, index):
    marker = next(marker for marker in face.face_markers.markers if marker.index == index)
    QTest.mouseClick(face.plots.widget.viewport(), Qt.LeftButton, pos=map_pos(face, marker.u, marker.v))


@pytest.mark.rendering
def test_sorts_rows_by_quality(face_with_named_markers):
    """Marker rows sort by their quality key."""
    host, _ = face_with_named_markers
    table = host.face.face_markers
    table.sortByColumn(0, Qt.AscendingOrder)
    keys = [table.model().index(row, 0).data(SORT_ROLE) for row in range(table.model().rowCount())]
    assert keys == sorted(keys)


@pytest.mark.rendering
def test_marker_explains_uncertainty_warning(face_with_named_markers):
    """Marker row explains its uncertainty warning."""
    host, _ = face_with_named_markers
    table = host.face.face_markers
    row = _marker_row(table, "High")
    assert "105 µm" in table.model().index(row, 0).data(Qt.ToolTipRole)
    assert table.model().index(row, 3).data() == "Warning" and table.model().index(row, 3).data(Qt.ToolTipRole)


@pytest.mark.rendering
def test_selecting_a_row_focuses_its_circle(face_with_named_markers):
    host, _ = face_with_named_markers
    table = host.face.face_markers
    table.selectRow(_marker_row(table, "High"))
    assert (host.edits.focus_kind, host.edits.circle_index) == ("circle", 1)


@pytest.mark.rendering
def test_second_circle_is_shared(face_with_named_markers):
    """Selecting two marker rows exposes both circles in the project selection."""
    host, plane_id = face_with_named_markers
    table = host.face.face_markers
    table.selectRow(_marker_row(table, "Low"))
    index = table.model().index(_marker_row(table, "High"), 0)
    table.selectionModel().select(index, QItemSelectionModel.Select | QItemSelectionModel.Rows)

    keys = host.window().project_state.selection.of_type(CircleKey)
    assert set(keys) == {CircleKey(host.state.open_scan, plane_id, index) for index in (0, 1)}


@pytest.mark.rendering
def test_click_highlights_marker_row(face_with_named_markers):
    """Clicking the marker highlights its row."""
    host, _ = face_with_named_markers
    table = host.face.face_markers
    table.selectRow(_marker_row(table, "High"))
    _click_marker(host.face, 0)
    assert host.edits.circle_index == 0 and table.highlight.isVisible()
    assert table.currentIndex().siblingAtColumn(1).data() == "Low"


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
def test_shows_distinct_export_name(marker_with_an_export_name):
    """Marker row shows its different export name."""
    table = marker_with_an_export_name
    assert table.currentIndex().siblingAtColumn(1).data() == "Low → Saved name"


@pytest.mark.rendering
def test_rename_targets_its_marker(qtbot, marker_with_an_export_name):
    """Editing a marker changes its own name."""
    table = marker_with_an_export_name
    table.edit(table.currentIndex().siblingAtColumn(1))
    editor = table.findChild(QLineEdit)
    assert editor.text() == "Low"
    editor.setText("Renamed")
    QTest.keyClick(editor, Qt.Key_Return)
    wait_for_result(qtbot, lambda: table.currentIndex().siblingAtColumn(1).data() == "Renamed", timeout=30_000)


@pytest.mark.rendering
def test_remove_marker_updates_table(face_with_named_markers):
    """Removing a circle updates the face table."""
    host, plane_id = face_with_named_markers
    table = host.face.face_markers
    host.browser.plane_tree.edits.delete_circles([(plane_id, 0)])
    assert {table.model().index(row, 1).data() for row in range(table.model().rowCount())} == {"High", "Missing"}


@pytest.fixture
def face_with_refittable_region(mark_window, qapp, qtbot):
    page = mark_window.mark_page
    points = page.state.full_points.copy()
    points[:1600, 0] += np.random.default_rng(0).normal(0, 0.02, 1600)
    page.browser.cloud.cancel_grid_build()
    page.state.replace_cloud(points, path=page.state.cloud_path)
    circles = [{"circle_index": index, "name": f"S{index}", "center": [1000, 40 + index * 15, 60],
                "normal": [1, 0, 0], "diameter_mm": 20.32, "status": "ok", "n_points": 100, "reasons": ["circular_feature"]} for index in range(4)]
    fitted_face(qtbot, page, circles)
    qtbot.waitUntil(lambda: page.face.face_markers.model().rowCount() == 4)
    return page.face


def _region_buttons(face):
    return face.fit_region_btn, face.uv_refit_btn, face.uv_clear_rect_btn


@pytest.mark.rendering
def test_empty_region_shows_disabled_tools(face_with_refittable_region):
    """Region tools are visible before a region is selected."""
    face = face_with_refittable_region
    assert all(button.isVisible() and not button.isEnabled() for button in _region_buttons(face))
    assert face.controls.region_hint.text().startswith("region: none · ")


@pytest.fixture
def face_with_selected_region(qtbot, face_with_refittable_region):
    face = face_with_refittable_region
    drag_region(face, (-40, -40), (40, 40))
    qtbot.waitUntil(lambda: face.region_indices() is not None)
    return face


@pytest.mark.rendering
def test_region_enables_tools(face_with_selected_region):
    """Selecting a region enables its tools."""
    face = face_with_selected_region
    assert all(button.isVisible() and button.isEnabled() for button in _region_buttons(face))
    assert face.controls.region_hint.text().endswith(" selected points")


@pytest.fixture
def face_after_region_refit(qtbot, mark_window, face_with_selected_region):
    face = face_with_selected_region
    face.uv_refit_btn.click()
    qtbot.waitUntil(lambda: not mark_window.job_queue.sequence.busy)
    return face


@pytest.mark.rendering
def test_region_refit_keeps_markers(face_after_region_refit):
    """Refitting a region preserves the plane markers."""
    face = face_after_region_refit
    assert "selection_refit" in face.active_plane_entry()["reasons"]
    assert face.face_markers.model().rowCount() == 4


@pytest.mark.rendering
def test_clear_keeps_undo_available(face_after_region_refit):
    face = face_after_region_refit
    face.uv_clear_rect_btn.click()
    assert all(button.isVisible() and not button.isEnabled() for button in _region_buttons(face))
    assert face.page.window().edit_history.action.isEnabled()


@pytest.mark.rendering
def test_refit_names_the_undo_action(face_after_region_refit):
    face = face_after_region_refit
    window = face.page.window()
    assert window.edit_history.action.text() == f"Undo {face.uv_refit_btn.text()}"


@pytest.mark.rendering
def test_undo_restores_original_fit(qtbot, face_after_region_refit):
    face = face_after_region_refit
    face.uv_clear_rect_btn.click()
    undo = face.page.window().edit_history.action
    undo.trigger()
    assert face.page.window().status_message(workspace="mark") == f"Undid {face.uv_refit_btn.text()}."
    assert "selection_refit" not in face.active_plane_entry().get("reasons", ())
    qtbot.waitUntil(lambda: face.has_current_map)
    fit = face.active_plane_entry()
    assert f"base MAD {fit['mad_sigma_mm'] * 1000:.0f} µm" in face.uv_meta_label.text()
    assert face.face_markers.model().rowCount() == 4
    assert face.region_bounds is None and not undo.isEnabled()


@pytest.mark.rendering
def test_undo_preserves_selected_region(mark_window, face_after_region_refit):
    face = face_after_region_refit
    assert mark_window.edit_history.action.isEnabled()

    mark_window.edit_history.action.trigger()

    assert "selection_refit" not in face.active_plane_entry().get("reasons", ())
    assert face.region_bounds is not None


@pytest.mark.rendering
def test_undo_refuses_missing_plane(qtbot, mark_window, face_with_selected_region):
    """An independently removed plane invalidates the window's undo commands."""

    face = face_with_selected_region
    page = mark_window.mark_page
    model = mark_window.project_state.mark
    fitted = page.edits.active_plane_id
    other = model.add_plane(model.plane(fitted).indices, name="Side")
    index = tree_row(page.browser.tree, ("plane", other))
    index.model().setData(index, "Side renamed")
    wait_for_result(qtbot, lambda: model.plane(other).name == "Side renamed")
    model.select(fitted)
    wait_for_result(qtbot, lambda: face.region_indices() is not None)
    face.uv_refit_btn.click()
    wait_for_result(qtbot, lambda: not mark_window.job_queue.sequence.busy)
    assert "selection_refit" in face.active_plane_entry()["reasons"]

    history = mark_window.edit_history
    model.delete_planes([fitted])

    assert history.action.isEnabled()
    history.action.trigger()
    wait_for_result(qtbot, lambda: not history.action.isEnabled() and not history.redo_action.isEnabled())
    assert "A plane affected by this edit has changed." in mark_window.status_message(workspace="mark")
    assert model.plane(other).name == "Side renamed"


@pytest.mark.rendering
def test_review_gear_survives_dock_move(qtbot, photo_window, qapp):
    """Review display gears keep controls live when the dock moves."""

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
def test_long_heading_keeps_plots_visible(qtbot, photo_window, qapp):
    """Long review heading leaves room for plots in a narrow dock."""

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
def test_gear_changes_only_point_sizes(qtbot, mark_window, qapp):
    """Mark 3d gear applies only point sizes."""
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
    count, selected, mad = fit["n_points"], fit["n_selected"], fit["mad_sigma_mm"] * 1000
    assert count < selected
    assert f"{count:,} of {selected:,} pts used · region MAD {mad:.0f} µm" in face.uv_meta_label.text()


@pytest.mark.rendering
def test_browser_counts_all_members(face_after_region_refit):
    page = face_after_region_refit.page
    plane = page.edits.active_plane()
    model = page.browser.tree.model()
    index = model.index_for_branch(PlaneKey(page.state.open_scan, plane["id"]), 2)
    assert model.headerData(index.column(), Qt.Horizontal) == "face points"
    assert index.data() == f"{len(plane['indices']):,}"


@pytest.mark.rendering
def test_warning_counts_region_points(face_with_refittable_region, mark_window, qtbot):
    """The small region warning names its point population."""
    face = face_with_refittable_region
    face.show_region((-1., 1., -1., 1.))
    qtbot.waitUntil(lambda: face.region_indices() is not None)
    count = len(face.region_indices())

    face.uv_refit_btn.click()

    assert f"within the residual band ({count:,}; need ≥ 50)" in mark_window.statusBar().currentMessage()


@pytest.mark.rendering
def test_table_replaces_previous_sticker(face_with_named_markers):
    page, _ = face_with_named_markers
    table = page.face.face_markers
    tree = page.browser.tree
    for name in ("High", "Low"):
        table.selectRow(_marker_row(table, name))

        assert tree.currentIndex().data() == name
        _, _, _, centres = page.scan_markers.scene_geometry()
        assert [point.label for point in centres if point.size is not None] == [name]
