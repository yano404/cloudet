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
