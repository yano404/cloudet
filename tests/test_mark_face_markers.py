"""Keep marker views current and apply edits to the selected circles."""

import numpy as np
import pytest

from mark_face_testbed import fitted_face
from photo_testbed import make_photo_window, mark_window, qapp  # noqa: F401 - fixtures
from window_actions import wait_for_result


def test_view_sectors_keep_the_map_directions():
    from cloudet.mark.marker_views import direction_counts

    distance, angle = np.meshgrid([0.65, 0.75, 0.85, 0.95], np.deg2rad(np.arange(-172.5, 180, 15)))
    # A gap toward negative u is missing on the left of both the map and the drawing.
    keep = np.cos(angle) > 0
    counts = direction_counts(distance[keep], angle[keep], 0.6, 1.0)
    assert counts == (0,) * 6 + (4,) * 12 + (0,) * 6


@pytest.fixture
def crossed_marker_views(mark_window, qapp, qtbot, monkeypatch):
    from threading import Event

    from PySide6.QtCore import Qt

    from cloudet.gui.mark import face_markers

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

    def put_marker(group_id, name):
        circle = {"circle_index": 0, "name": name, "center": [1000, 40, 60], "normal": [1, 0, 0],
                  "diameter_mm": 20.32, "reasons": ["circular_feature"], "support_plane_index": 0}
        fit = dict(model.group(group_id).fit)
        fit["circles"] = [circle]
        model.update_group(group_id, fit=fit)

    monkeypatch.setattr(face_markers, "_compute_views", compute)
    try:
        model.select(first, "plane", 0)
        put_marker(first, "FIRST")
        wait_for_result(qtbot, started[0].is_set, timeout=30_000)
        model.select(second, "plane", 0)
        put_marker(second, "SECOND")
        qtbot.waitUntil(lambda: page.face.has_current_map and table.rowCount() == 1)
        before_release = table.item(0, 0).data(Qt.UserRole)
        release[0].set()
        wait_for_result(qtbot, started[1].is_set, timeout=30_000)
        after_first = table.item(0, 0).data(Qt.UserRole)
        release[1].set()
        wait_for_result(qtbot, lambda: table.item(0, 0) is not None and table.item(0, 0).data(Qt.UserRole) is not None, timeout=30_000)
        yield page, second, put_marker, calls, messages, before_release, after_first
    finally:
        for done in release:
            done.set()


@pytest.mark.rendering
def test_marker_views_ignore_the_result_for_the_previous_face(crossed_marker_views):
    from PySide6.QtCore import Qt

    page, _, _, _, messages, before_release, after_first = crossed_marker_views
    table = page.face.face_markers
    assert "Calculating marker views …" in messages
    assert before_release is None and after_first is None
    assert table.item(0, 1).text() == "SECOND"
    assert "Marker views ready" in messages
    assert table.item(0, 0).data(Qt.UserRole)[0] == (2,) * 24


@pytest.mark.rendering
def test_marker_views_reuse_the_geometry_after_renaming(crossed_marker_views):
    from PySide6.QtCore import Qt

    page, group, put_marker, calls, *_ = crossed_marker_views
    table = page.face.face_markers
    slot = page.edits.aux(page.face.active_plane_entry())
    slot["uv_basis"] = dict(slot["uv_basis"])
    put_marker(group, "RENAMED")
    assert table.item(0, 0).data(Qt.UserRole)[0] == (2,) * 24
    assert table.item(0, 1).text() == "RENAMED" and calls == ["FIRST", "SECOND"]


@pytest.fixture
def saved_marker_face(qtbot, mark_window):
    page = mark_window.mark_page
    circles = [{"circle_index": index, "name": f"S{index}", "center": [1000, 40 + 15 * index, 60],
                "normal": [1, 0, 0], "diameter_mm": 20.32, "status": "ok", "n_points": 100,
                "support_plane_index": 0, "reasons": ["circular_feature"]} for index in range(4)]
    group = fitted_face(qtbot, page, circles)
    mark_window.project_state.mark.save_all()
    table = page.face.face_markers
    qtbot.waitUntil(lambda: table.rowCount() == len(circles))
    return page, table, group


@pytest.fixture
def marker_delete_prompts(saved_marker_face, mark_window, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox

    page, table, group = saved_marker_face
    prompts = []

    def answer(dialog):
        prompts.append(dialog.text())
        return QMessageBox.Cancel if len(prompts) == 1 else QMessageBox.Yes

    monkeypatch.setattr(mark_window.dialogs, "run", answer)
    table.setFocus()
    table.selectRow(0)
    QTest.keyClick(table, Qt.Key_Backspace)
    assert prompts == ["Delete S0?"] and table.rowCount() == 4
    QTest.keyClick(table, Qt.Key_Delete)
    return page, table, group, prompts


@pytest.mark.rendering
def test_marker_delete_shortcuts_respect_the_confirmation(marker_delete_prompts):
    _, table, _, prompts = marker_delete_prompts
    assert prompts == ["Delete S0?", "Delete S0?"] and table.rowCount() == 3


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

    position = table.visualItemRect(table.item(1, 1)).center()
    context = QContextMenuEvent(QContextMenuEvent.Mouse, position, table.viewport().mapToGlobal(position))
    qapp.sendEvent(table.viewport(), context)
    menu = qapp.activePopupWidget()
    assert isinstance(menu, QMenu)
    assert [action.text() for action in menu.actions()] == ["Delete marker"]
    QTest.mouseClick(menu, Qt.LeftButton, pos=menu.actionGeometry(menu.actions()[0]).center())
    qtbot.waitUntil(lambda: len(prompts) == 3)
    return page, group, prompts


@pytest.mark.rendering
def test_delete_from_the_context_menu_removes_the_selected_batch(deleted_marker_batch):
    page, group, prompts = deleted_marker_batch
    assert len(prompts) == 3 and prompts[-1].startswith("Delete 2 markers?")
    assert [circle["name"] for circle in page.edits.get_group(group)["fit"]["circles"]] == ["S3"]
    assert {row.name for row in page.stickers.marker_rows if row.scan == "scan_1" and row.group_id == group} == {"S3"}


@pytest.mark.rendering
def test_switching_scans_keeps_the_unsaved_marker_deletion(deleted_marker_batch):
    page, group, _ = deleted_marker_batch
    assert page.scans.has_dirty_groups()
    page.scans.open_cloud_now("scan_2")
    page.scans.open_cloud_now("scan_1")
    assert [circle["name"] for circle in page.edits.get_group(group)["fit"]["circles"]] == ["S3"]
    assert page.scans.has_dirty_groups()
