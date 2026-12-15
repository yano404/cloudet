"""Keep marker views current and apply edits to the selected circles."""

import numpy as np
import pytest

from cloudet.gui.mark.marker_view_glyphs import BANDS_ROLE
from tests.support.mark_face_testbed import fitted_face
from tests.support.photo_testbed import make_photo_window, mark_window, qapp  # noqa: F401 - fixtures
from tests.support.window_actions import wait_for_result


def test_sectors_follow_map_axes():
    """View sectors keep the map directions."""
    from cloudet.mark.marker_views import direction_counts

    distance, angle = np.meshgrid([0.65, 0.75, 0.85, 0.95], np.deg2rad(np.arange(-172.5, 180, 15)))
    # A gap toward negative u is missing on the left of both the map and the drawing.
    keep = np.cos(angle) > 0
    counts = direction_counts(distance[keep], angle[keep], 0.6, 1.0)
    assert counts == (0,) * 6 + (4,) * 12 + (0,) * 6


@pytest.fixture
def crossed_marker_views(mark_window, qapp, qtbot, monkeypatch):
    from threading import Event

    from cloudet.gui.mark import plane_markers

    page = mark_window.mark_page
    model = mark_window.project_state.mark
    table = page.face.face_markers
    first, second = fitted_face(qtbot, page), fitted_face(qtbot, page)
    messages = []
    mark_window.statusBar().messageChanged.connect(messages.append)
    started = [Event(), Event()]
    release = [Event(), Event()]
    calls = []

    def compute(request, cancelled):
        index = len(calls)
        calls.append(request.markers[0].name)
        started[index].set()
        assert release[index].wait(5)
        return {0: ((index + 1,) * 24, (0,) * 24)}

    def put_marker(plane_id, name):
        circle = {"circle_index": 0, "name": name, "center": [1000, 40, 60], "normal": [1, 0, 0],
                  "diameter_mm": 20.32, "reasons": ["circular_feature"]}
        fit = dict(model.plane(plane_id).fit)
        fit["circles"] = [circle]
        model.update_plane(plane_id, fit=fit)

    monkeypatch.setattr(plane_markers, "_compute_views", compute)
    try:
        model.select(first, "plane", 0)
        put_marker(first, "FIRST")
        wait_for_result(qtbot, started[0].is_set, timeout=30_000)
        model.select(second, "plane", 0)
        put_marker(second, "SECOND")
        qtbot.waitUntil(lambda: page.face.has_current_map and table.model().rowCount() == 1)
        before_release = table.model().index(0, 0).data(BANDS_ROLE)
        release[0].set()
        wait_for_result(qtbot, started[1].is_set, timeout=30_000)
        after_first = table.model().index(0, 0).data(BANDS_ROLE)
        release[1].set()
        wait_for_result(qtbot, lambda: table.model().index(0, 0).data(BANDS_ROLE) is not None, timeout=30_000)
        yield page, second, put_marker, calls, messages, before_release, after_first
    finally:
        for done in release:
            done.set()


@pytest.mark.rendering
def test_views_discard_previous_face_result(crossed_marker_views):
    """Marker views ignore the result for the previous face."""
    page, _, _, _, messages, before_release, after_first = crossed_marker_views
    table = page.face.face_markers
    assert "Calculating marker views …" in messages
    assert before_release is None and after_first is None
    assert table.model().index(0, 1).data() == "SECOND"
    assert "Marker views ready" in messages
    assert table.model().index(0, 0).data(BANDS_ROLE)[0] == (2,) * 24


@pytest.mark.rendering
def test_rename_reuses_marker_geometry(crossed_marker_views):
    """Marker views reuse the geometry after renaming."""
    page, group, put_marker, calls, *_ = crossed_marker_views
    table = page.face.face_markers
    slot = page.edits.aux(page.face.active_plane_entry())
    slot["uv_basis"] = dict(slot["uv_basis"])
    put_marker(group, "RENAMED")
    assert table.model().index(0, 0).data(BANDS_ROLE)[0] == (2,) * 24
    assert table.model().index(0, 1).data() == "RENAMED" and calls == ["FIRST", "SECOND"]


@pytest.fixture
def saved_marker_face(qtbot, mark_window):
    page = mark_window.mark_page
    circles = [{"circle_index": index, "name": f"S{index}", "center": [1000, 40 + 15 * index, 60],
                "normal": [1, 0, 0], "diameter_mm": 20.32, "status": "ok", "n_points": 100, "reasons": ["circular_feature"]} for index in range(4)]
    group = fitted_face(qtbot, page, circles)
    mark_window.project_state.mark.save()
    table = page.face.face_markers
    qtbot.waitUntil(lambda: table.model().rowCount() == len(circles))
    return page, table, group


@pytest.fixture
def marker_delete_prompts(saved_marker_face, mark_window, monkeypatch, qtbot):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox

    page, table, group = saved_marker_face
    prompts = []

    def answer(dialog):
        prompts.append(dialog.text())
        return QMessageBox.Cancel if len(prompts) == 1 else QMessageBox.Yes

    monkeypatch.setattr(mark_window.dialogs, "run", answer)
    qtbot.waitUntil(lambda: not mark_window.job_queue.sequence.busy)
    table.setFocus()
    table.selectRow(0)
    QTest.keyClick(table, Qt.Key_Backspace)
    qtbot.waitUntil(lambda: len(prompts) == 1)
    assert prompts == ["Delete S0?"] and table.model().rowCount() == 4
    QTest.keyClick(table, Qt.Key_Delete)
    qtbot.waitUntil(lambda: len(prompts) == 2 and table.model().rowCount() == 3)
    return page, table, group, prompts


@pytest.mark.rendering
def test_delete_shortcuts_confirm(marker_delete_prompts):
    """Marker delete shortcuts respect the confirmation."""
    _, table, _, prompts = marker_delete_prompts
    assert prompts == ["Delete S0?", "Delete S0?"] and table.model().rowCount() == 3


@pytest.fixture
def deleted_marker_batch(qtbot, qapp, marker_delete_prompts):
    from PySide6.QtCore import QItemSelectionModel, Qt
    from PySide6.QtGui import QContextMenuEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMenu

    page, table, group, prompts = marker_delete_prompts
    table.selectRow(0)
    table.selectionModel().select(table.model().index(1, 1), QItemSelectionModel.Select | QItemSelectionModel.Rows)
    assert len(table.selectionModel().selectedRows(1)) == 2

    position = table.visualRect(table.model().index(1, 1)).center()
    context = QContextMenuEvent(QContextMenuEvent.Mouse, position, table.viewport().mapToGlobal(position))
    qapp.sendEvent(table.viewport(), context)
    menu = qapp.activePopupWidget()
    assert isinstance(menu, QMenu)
    assert [action.text() for action in menu.actions()] == ["Delete marker"]
    QTest.mouseClick(menu, Qt.LeftButton, pos=menu.actionGeometry(menu.actions()[0]).center())
    qtbot.waitUntil(lambda: len(prompts) == 3)
    return page, group, prompts


@pytest.mark.rendering
def test_menu_deletes_selected_markers(deleted_marker_batch):
    """Delete from the context menu removes the selected batch."""
    page, group, prompts = deleted_marker_batch
    assert len(prompts) == 3 and prompts[-1].startswith("Delete 2 markers?")
    assert [circle["name"] for circle in page.edits.get_plane(group)["fit"]["circles"]] == ["S3"]
    assert {row.name for row in page.stickers.sticker_panel_rows if row.scan == "scan_1" and row.plane_id == group} == {"S3"}


@pytest.mark.rendering
def test_scan_switch_keeps_unsaved_deletion(deleted_marker_batch):
    """Switching scans keeps the unsaved marker deletion."""
    page, group, _ = deleted_marker_batch
    assert page.scans.has_dirty_planes()
    page.scans.open_cloud_now("scan_2")
    page.scans.open_cloud_now("scan_1")
    assert [circle["name"] for circle in page.edits.get_plane(group)["fit"]["circles"]] == ["S3"]
    assert page.scans.has_dirty_planes()
