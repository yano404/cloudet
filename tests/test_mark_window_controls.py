from __future__ import annotations

from cloudet.gui.common.jobs import JobName
import pytest
from photo_testbed import make_photo_window, mark_window, qapp
from support import read_project_json


pytestmark = pytest.mark.rendering


def test_a_late_mark_display_result_cannot_draw_after_close(mark_window, monkeypatch):
    host = mark_window.mark_page
    assert mark_window.close()
    assert host.closed

    def draw():
        pytest.fail("a late display result drew on the closed VTK view")

    monkeypatch.setattr(host.render_panel, "scene_geometry", draw)
    host.publish_view()


def test_close_during_scan_load_leaves_the_window_open(mark_window, qtbot, monkeypatch):
    from threading import Event

    from cloudet.gui.mark import scans

    read_cloud = scans.read_cloud_for_browser
    started, release = Event(), Event()

    def held_read(*args, **kwargs):
        started.set()
        assert release.wait(timeout=10)
        return read_cloud(*args, **kwargs)

    monkeypatch.setattr(scans, "read_cloud_for_browser", held_read)
    tree = mark_window.mark_page.groups_panel.tree
    second = tree.topLevelItem(1)
    try:
        tree.itemDoubleClicked.emit(second, 0)
        qtbot.waitUntil(started.is_set)

        assert not mark_window.close()
        assert mark_window.isVisible()
        assert not mark_window.closed
    finally:
        release.set()
        qtbot.waitUntil(lambda: not mark_window.job_queue.sequence.busy)


def test_markers_filter_follows_scan_and_sort_and_opens_circle(mark_window):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QPushButton

    from cloudet.gui.mark.marker_observations import MARKER_COLUMNS

    host = mark_window.mark_page
    stickers = host.stickers
    dock = host.stickers.dock
    table = stickers.table
    assert dock.windowTitle() == "Markers of this scan"
    assert mark_window.dockWidgetArea(dock) == Qt.BottomDockWidgetArea
    assert mark_window.dockWidgetArea(host.uv_panel.dock) == Qt.RightDockWidgetArea
    assert [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())] == list(MARKER_COLUMNS)
    assert {b.text() for b in dock.findChildren(QPushButton) if b.isVisibleTo(dock)} == {
        "Refresh", "Measure marker points", "Export markers…", "Warnings…",
    }

    def visible_scans():
        return {table.item(row, MARKER_COLUMNS.index("Scan")).text()
                for row in range(table.rowCount()) if not table.isRowHidden(row)}

    assert visible_scans() == {"scan_1"}
    stickers.all_scans.setChecked(True)
    assert visible_scans() == {"scan_1", "scan_2"}
    stickers.all_scans.setChecked(False)
    table.sortItems(MARKER_COLUMNS.index("Scan"), Qt.DescendingOrder)
    assert visible_scans() == {"scan_1"}
    host.scans_panel.open_cloud_now("scan_2")
    assert visible_scans() == {"scan_2"}

    circle = {"circle_index": 0, "name": "Test sticker", "center": [20, 20, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "reasons": ["circular_feature"]}
    gid = host.window().project_state.mark.add_group([0, 1, 2], fit={"circles": [circle]})
    row = next(row for row in range(table.rowCount()) if table.item(row, 2).text() == "Test sticker")
    assert not table.isRowHidden(row)
    table.cellDoubleClicked.emit(row, 2)
    assert host.edits.active_group_id == gid and host.edits.focus_kind == "circle" and host.edits.circle_index == 0


@pytest.mark.parametrize("binary", [True, False])
def test_add_scans_refuses_a_truncated_cloud(mark_window, tmp_path, monkeypatch, binary):
    import numpy as np
    from PySide6.QtWidgets import QFileDialog

    from cloudet.core.plyio import write_ply_xyz

    path = tmp_path / "incomplete.ply"
    write_ply_xyz(path, np.array([[1., 2., 3.], [4., 5., 6.]]), binary=binary)
    content = path.read_bytes()
    path.write_bytes(content[:-1] if binary else b"".join(content.splitlines(keepends=True)[:-1]))
    catalog = mark_window.project_state.view.root / "scans.json"
    before = catalog.read_bytes()
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: ([str(path)], ""))

    mark_window.add_ply_files_action.trigger()

    assert "PLY truncated" in mark_window.statusBar().currentMessage()
    assert catalog.read_bytes() == before


def test_save_shortcut_follows_mark_workspace(mark_window, qtbot, monkeypatch):
    from PySide6.QtCore import Qt

    window = mark_window
    host = window.mark_page
    calls = []
    monkeypatch.setattr(host.groups_panel.planes, "save_all_groups", lambda: calls.append("save"))
    window.activateWindow()
    for count, widget in enumerate((host.window().view3d.plotter, host.groups_panel.tree), 1):
        widget.setFocus()
        qtbot.waitUntil(widget.hasFocus)
        qtbot.keyClick(widget, Qt.Key_S, Qt.ControlModifier)
        assert calls == ["save"] * count
    window.set_workspace("register")
    qtbot.keyClick(window, Qt.Key_S, Qt.ControlModifier)
    assert calls == ["save", "save"]


def test_escape_cancels_marker_fitting_in_face(mark_window, qtbot):
    from PySide6.QtCore import Qt

    host = mark_window.mark_page
    face = host.uv_panel.plot_widget
    mark_window.activateWindow()
    face.setFocus()
    qtbot.waitUntil(face.hasFocus)
    fit_marker = host.uv_panel.uv_fit_circle_btn
    fit_marker.setChecked(True)
    qtbot.keyClick(face, Qt.Key_Escape)
    assert not fit_marker.isChecked()


def test_mark_layout_is_independent_and_view_restores_each_dock(qtbot, mark_window, qapp, monkeypatch):
    from PySide6.QtCore import Qt

    from cloudet.gui.common import docks
    from cloudet.gui.window import ProjectWindow
    window = mark_window
    host = window.mark_page
    assert window.pages.currentWidget() is window.view3d
    assert host.isVisibleTo(window)
    assert host.window().view3d.plotter.width() >= window.width() / 4
    assert window.mark_path.text() == "Mark · scans/scan_1/ · registration/markers.json"
    assert window.frame_label.text() == "frame: the scan's own (as exported)"
    assert [a.text() for a in window.view_menu.actions() if a.isEnabled() and not a.isSeparator()] == [
        "Hide Browser Pane", "Hide Face Pane", "Hide Markers of this scan Pane", "Reset Workspace Layout",
    ]
    action = window.menu_actions["mark_markers"]
    assert action.text() == "Hide Markers of this scan Pane"
    assert host.stickers.dock.close()
    action.trigger()
    assert host.stickers.dock.isVisible()
    host.uv_panel.dock.setFloating(True)
    host.uv_panel.dock.move(100, 100)
    qtbot.waitUntil(host.uv_panel.dock.isFloating)
    window.set_workspace("register")
    assert not host.uv_panel.dock.isVisible()
    assert docks.layout_settings().contains("layout/mark")
    assert docks.layout_settings().contains("layout/register")
    window.set_workspace("mark")
    assert host.uv_panel.dock.isFloating() and host.uv_panel.dock.isVisible()
    assert window.close()

    again = ProjectWindow(window.project_state.view.root)
    again.show()
    again.set_workspace("mark")
    qtbot.waitUntil(again.mark_page.uv_panel.dock.isFloating)
    assert again.mark_page.uv_panel.dock.isFloating()
    again.reset_layout_action.trigger()
    assert not again.mark_page.uv_panel.dock.isFloating()
    assert again.dockWidgetArea(again.mark_page.stickers.dock) == Qt.BottomDockWidgetArea
    assert not docks.layout_settings().contains("layout/mark")
    assert docks.layout_settings().contains("layout/register")
    assert again.close()


def test_mark_reopens_the_scan_docks_in_a_saved_layout(mark_window):
    host = mark_window.mark_page
    host.uv_panel.dock.close()
    host.stickers.dock.close()

    mark_window.set_workspace("register")
    mark_window.set_workspace("mark")

    assert all(dock.isVisible() for dock in (host.groups_panel.dock, host.uv_panel.dock, host.stickers.dock))


def test_opening_a_scan_restores_the_closed_tools(mark_window, qtbot):
    host = mark_window.mark_page
    host.uv_panel.dock.close()
    host.stickers.dock.close()
    qtbot.waitUntil(lambda: not host.window().job_queue.sequence.busy)
    assert host.uv_panel.dock.isHidden() and host.stickers.dock.isHidden()

    scan = next(host.groups_panel.tree.topLevelItem(index) for index in range(host.groups_panel.tree.topLevelItemCount())
                if host.groups_panel.tree.topLevelItem(index).text(0) == "scan_2")
    host.groups_panel.tree.itemDoubleClicked.emit(scan, 0)
    qtbot.waitUntil(lambda: host.state.open_scan == "scan_2")

    assert host.uv_panel.dock.isVisible() and host.stickers.dock.isVisible()


def test_mark_asks_only_when_dirty_and_register_reads_the_saved_sticker(mark_window, monkeypatch):
    import json

    from PySide6.QtWidgets import QMessageBox

    from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers

    window = mark_window
    host = window.mark_page
    answers = iter((QMessageBox.Cancel, QMessageBox.Discard, QMessageBox.Save))
    prompts = []

    def reply(dlg):
        prompts.append(dlg.text())
        return next(answers)

    monkeypatch.setattr(window, "run_dialog", reply)
    window.set_workspace("register")
    window.set_workspace("mark")
    assert not prompts
    host.window().project_state.mark.add_group([0, 1, 2], name="to discard")
    window.ws_buttons["register"].click()
    assert window.workspace == "mark" and window.ws_buttons["mark"].isChecked()
    assert host.scans_panel.has_dirty_groups()
    window.set_workspace("register")
    assert window.workspace == "register" and not host.scans_panel.has_dirty_groups()
    assert not host.edits.groups

    window.set_workspace("mark")
    circle = {"circle_index": 0, "name": "SAVED_MARK", "center": [20, 20, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "status": "ok", "reasons": ["circular_feature"],
              "dot": {"face_xyz": [20, 20, 0], "normal": [0, 0, 1], "height_mm": 0.2, "n_dot": 12}}
    host.window().project_state.mark.add_group([0, 1, 2], fit={"circles": [circle]})
    window.set_workspace("register")
    assert prompts == ["Save Mark changes before leaving?"] * 3
    assert not host.scans_panel.has_dirty_groups()
    markers = load_markers(window.project_state.view.root)
    assert any(o.marker == "SAVED_MARK" and o.kind == "sticker" for o in markers.observations)
    window.register_panes.table.set_kind("sticker")
    assert any("SAVED_MARK" in window.register_panes.table.table.item(row, 3).text() for row in range(window.register_panes.table.table.rowCount()))

    save_markers(window.project_state.view.root, MarkerSet([*markers.observations, Observation("scan_1", "FROM_REGISTER", (0, 0, 0))]))
    transform_file = window.project_state.view.root / "registration" / "transforms.json"
    solution = read_project_json(transform_file)
    solution["created"] = "2026-12-03T03:00:00+00:00"
    transform_file.write_text(json.dumps(solution))
    window.set_workspace("mark")
    table = host.stickers.table
    assert any(table.item(row, 2).text() == "FROM_REGISTER" for row in range(table.rowCount()))
    assert host.window().project_state.view.registration["created"] == solution["created"]


def test_register_job_waits_for_the_mark_edit(mark_window, qtbot):
    window = mark_window
    results = []
    with window.job_queue.editing():
        window.job_queue.submit(JobName.CHECK, lambda _cancelled: "complete", results.append)
        qtbot.waitUntil(lambda: not window.job_queue.active[JobName.CHECK].isRunning())
        assert results == []
    qtbot.waitUntil(lambda: results == ["complete"])


def test_mark_buttons_are_blue_only_when_they_write_a_file(mark_window):
    from PySide6.QtWidgets import QPushButton

    host = mark_window.mark_page
    blue = sorted(button.text()
                  for pane in (host, host.groups_panel.dock, host.uv_panel.dock, host.stickers.dock)
                  for button in pane.findChildren(QPushButton) if button.objectName() == "primaryBtn")
    assert blue == sorted(["Save All", "Export markers…", "Apply"])
    assert (host.groups_panel.fit_btn.objectName(), host.settings_panel.apply_btn.objectName()) == ("secondaryBtn", "primaryBtn")
    # other roles keep their own look: the red Delete and the depth candidate arrows
    assert host.groups_panel.delete_btn.objectName() == "dangerBtn"
    arrows = host.groups_panel.depth_prev_btn, host.groups_panel.depth_next_btn
    assert [b.objectName() for b in arrows] == ["depthArrow", "depthArrow"]
    assert host.uv_panel.uv_fit_circle_btn.isCheckable()  # its blue is the waiting state, kept


def test_entering_mark_reads_the_saved_registration_once(mark_window, monkeypatch):
    from threading import get_ident

    from cloudet.data import registration_files

    window = mark_window
    window.set_workspace("register")
    read_registration = registration_files.load_registration
    window_thread = get_ident()
    window_reads = []

    def track_read(root, *args, **kwargs):
        if get_ident() == window_thread:
            window_reads.append(root)
        return read_registration(root, *args, **kwargs)

    monkeypatch.setattr(registration_files, "load_registration", track_read)
    window.set_workspace("mark")

    assert window_reads == [window.project_state.view.root]


def test_switching_workspaces_keeps_the_native_view(mark_window):
    viewport = mark_window.view3d
    plotter = viewport.plotter

    mark_window.set_workspace("register")
    assert viewport.plotter is plotter
    mark_window.set_workspace("mark")

    assert mark_window.pages.currentWidget() is viewport
    assert viewport.plotter is plotter


def test_browser_shows_a_dot_beside_each_scan(mark_window):
    tree = mark_window.mark_page.groups_panel.tree
    assert tree.topLevelItemCount() == 2

    assert all(not tree.topLevelItem(index).icon(0).isNull() for index in range(tree.topLevelItemCount()))


def test_marker_actions_stay_outside_the_scrolling_table(mark_window):
    from PySide6.QtWidgets import QPushButton, QScrollArea

    dock = mark_window.mark_page.stickers.dock
    table_area = dock.findChild(QScrollArea)
    names = {"Refresh", "Measure marker points", "Export markers…"}
    actions = [button for button in dock.findChildren(QPushButton) if button.text() in names]

    assert {button.text() for button in actions} == names
    assert all(not table_area.isAncestorOf(button) for button in actions)
