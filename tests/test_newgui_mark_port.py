"""The old Mark panels running inside the new window."""

from __future__ import annotations

import pytest

from test_newgui import _photo_project, qapp  # noqa: F401 - fixture


@pytest.fixture
def mark_window(qapp, tmp_path):
    from cloudet.app2.window import NewWindow

    win = NewWindow(_photo_project(tmp_path))
    win.raise_errors = True
    win.show()
    win.set_workspace("mark")
    qapp.processEvents()
    yield win
    if not win.closed:
        win.mark_host.model.discard_all()
        win.close()


def test_a_late_mark_display_result_cannot_draw_after_close(mark_window, monkeypatch):
    host = mark_window.mark_host
    assert mark_window.close()
    assert host.closed

    def draw():
        pytest.fail("a late display result drew on the closed VTK view")

    monkeypatch.setattr(host.render_panel, "sync_view", draw)
    host._sync_view_listeners()


def test_markers_filter_follows_scan_and_sort_and_opens_circle(mark_window):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QPushButton

    from cloudet.ui.scans_panel import MARKER_COLUMNS

    host = mark_window.mark_host
    scans = host.scans_panel
    dock = host.markers_dock
    table = scans.mk_table
    assert dock.windowTitle() == "MARKERS OF THIS SCAN"
    assert host.dockWidgetArea(dock) == Qt.BottomDockWidgetArea
    assert host.dockWidgetArea(host.uv_dock) == Qt.RightDockWidgetArea
    assert [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())] == list(MARKER_COLUMNS)
    assert {b.text() for b in dock.findChildren(QPushButton)} >= {
        "Refresh", "Enter markers…", "Measure marker points", "Export markers…",
    }

    def visible_scans():
        return {table.item(row, MARKER_COLUMNS.index("Scan")).text()
                for row in range(table.rowCount()) if not table.isRowHidden(row)}

    assert visible_scans() == {"scan_1"}
    scans.all_scans.setChecked(True)
    assert visible_scans() == {"scan_1", "scan_2"}
    scans.all_scans.setChecked(False)
    table.sortItems(MARKER_COLUMNS.index("Scan"), Qt.DescendingOrder)
    assert visible_scans() == {"scan_1"}
    scans.ms_choose("scan_2")
    assert visible_scans() == {"scan_2"}

    circle = {"circle_index": 0, "name": "Test sticker", "center": [20, 20, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "reasons": ["circular_feature"]}
    gid = host.model.add_group([0, 1, 2], fit={"circles": [circle]})
    row = next(row for row in range(table.rowCount()) if table.item(row, 2).text() == "Test sticker")
    assert not table.isRowHidden(row)
    table.cellDoubleClicked.emit(row, 2)
    assert host.active_group_id == gid and host._tree_focus == "circle" and host._active_circle_index == 0


def test_mark_shortcuts_use_the_outer_window_and_face_escape_stays_local(mark_window, qapp, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    win = mark_window
    host = win.mark_host
    calls = []
    monkeypatch.setattr(host.groups_panel, "_save_all", lambda: calls.append("save"))
    win.activateWindow()
    host.tree.setFocus()
    qapp.processEvents()
    QTest.keyClick(host.tree, Qt.Key_S, Qt.ControlModifier)
    assert calls == ["save"]

    face = host.uv_panel._uv_glw
    face.setFocus()
    qapp.processEvents()
    btn = host.uv_panel.uv_fit_circle_btn
    btn.setChecked(True)
    QTest.keyClick(face, Qt.Key_Escape)
    assert not btn.isChecked()

    win.set_workspace("register")
    QTest.keyClick(win, Qt.Key_S, Qt.ControlModifier)
    assert calls == ["save"]


def test_mark_layout_is_independent_and_view_restores_each_dock(mark_window, qapp, monkeypatch):
    from PySide6.QtCore import Qt

    from cloudet.app2 import docks
    from cloudet.app2.window import NewWindow
    from cloudet.ui import workspace_panel

    def old_settings(*args):
        pytest.fail("Mark read or wrote the old window's layout settings")

    monkeypatch.setattr(workspace_panel, "QSettings", old_settings)
    win = mark_window
    host = win.mark_host
    assert win.mark_path.text() == "Mark · scans/scan_1/ · registration/markers.json"
    assert win.frame_label.text() == "frame: the scan's own (as exported)"
    assert [a.text() for a in win.view_menu.actions() if a.isVisible() and not a.isSeparator()] == [
        "Browser", "Face", "MARKERS OF THIS SCAN", "Reset layout",
    ]
    assert win.mark_menu_actions[2].text() == "MARKERS OF THIS SCAN"
    assert host.markers_dock.close()
    win.mark_menu_actions[2].trigger()
    assert host.markers_dock.isVisible()
    host.uv_dock.setFloating(True)
    host.uv_dock.move(100, 100)
    qapp.processEvents()
    win.set_workspace("register")
    assert not host.uv_dock.isVisible()
    assert docks.layout_settings().contains("layout/mark")
    assert docks.layout_settings().contains("layout/register")
    win.set_workspace("mark")
    assert host.uv_dock.isFloating() and host.uv_dock.isVisible()
    assert win.close()

    again = NewWindow(win.project_root)
    again.show()
    again.set_workspace("mark")
    qapp.processEvents()
    assert again.mark_host.uv_dock.isFloating()
    again.reset_layout_action.trigger()
    assert not again.mark_host.uv_dock.isFloating()
    assert again.mark_host.dockWidgetArea(again.mark_host.markers_dock) == Qt.BottomDockWidgetArea
    assert not docks.layout_settings().contains("layout/mark")
    assert docks.layout_settings().contains("layout/register")
    assert again.close()


def test_mark_asks_only_when_dirty_and_register_reads_the_saved_sticker(mark_window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.registration.markers import MarkerSet, Observation, load_markers, save_markers

    win = mark_window
    host = win.mark_host
    answers = iter((QMessageBox.Cancel, QMessageBox.Discard, QMessageBox.Save))
    prompts = []

    def reply(dlg):
        prompts.append(dlg.text())
        return next(answers)

    monkeypatch.setattr(win, "run_dialog", reply)
    win.set_workspace("register")
    win.set_workspace("mark")
    assert not prompts
    host.model.add_group([0, 1, 2], name="to discard")
    win.ws_buttons["register"].click()
    assert win.workspace == "mark" and win.ws_buttons["mark"].isChecked()
    assert host.scans_panel.ms_dirty()
    win.set_workspace("register")
    assert win.workspace == "register" and not host.scans_panel.ms_dirty()
    assert not host.groups

    win.set_workspace("mark")
    circle = {"circle_index": 0, "name": "SAVED_MARK", "center": [20, 20, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "status": "ok", "reasons": ["circular_feature"],
              "dot": {"face_xyz": [20, 20, 0], "normal": [0, 0, 1], "height_mm": 0.2, "n_dot": 12}}
    host.model.add_group([0, 1, 2], fit={"circles": [circle]})
    win.set_workspace("register")
    assert prompts == ["Save Mark changes before leaving?"] * 3
    assert not host.scans_panel.ms_dirty()
    markers = load_markers(win.project_root)
    assert any(o.marker == "SAVED_MARK" and o.kind == "sticker" for o in markers.observations)
    win.table.set_kind("sticker")
    assert any("SAVED_MARK" in win.table.table.item(row, 3).text() for row in range(win.table.table.rowCount()))

    save_markers(win.project_root, MarkerSet([*markers.observations, Observation("scan_1", "FROM_REGISTER", (0, 0, 0))]))
    win.set_workspace("mark")
    table = host.scans_panel.mk_table
    assert any(table.item(row, 2).text() == "FROM_REGISTER" for row in range(table.rowCount()))


def test_window_close_keeps_the_old_mark_confirmation(mark_window, monkeypatch):
    win = mark_window
    host = win.mark_host
    host.model.add_group([0, 1, 2], name="close saves this")
    decisions = iter(("cancel", "save"))
    monkeypatch.setattr(host.scans_panel, "_ms_ask_unsaved", lambda *args: next(decisions))
    assert not win.close()
    assert not win.closed
    assert win.close()
    assert win.closed and not host.scans_panel.ms_dirty()
    assert (win.project_root / "scans" / host.open_scan / "groups" / "group_000.json").is_file()


def test_finished_register_job_is_applied_after_mark_stops_pumping(mark_window, qapp):
    from time import monotonic, sleep

    win = mark_window
    host = win.mark_host
    calls = []
    host.pumping = 1
    try:
        assert not win.guard(lambda: calls.append("unexpected"))
        win.start_job("test", lambda _cancelled: "complete", calls.append)
        win.jobs["test"].wait()
        qapp.processEvents()
        assert calls == [] and "test" in win.jobs
    finally:
        host.pumping = 0
    deadline = monotonic() + 2
    while not calls and monotonic() < deadline:
        qapp.processEvents()
        sleep(0.01)
    assert calls == ["complete"] and "test" not in win.jobs
