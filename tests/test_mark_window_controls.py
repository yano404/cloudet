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
    tree = mark_window.mark_page.browser.tree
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


def test_mark_places_the_tools_around_the_scan(mark_window):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QPushButton

    from cloudet.gui.mark.marker_observations import MARKER_COLUMNS

    page = mark_window.mark_page
    dock = page.stickers.dock
    table = page.stickers.table
    assert dock.windowTitle() == "Markers of this scan"
    assert mark_window.dockWidgetArea(dock) == Qt.BottomDockWidgetArea
    assert mark_window.dockWidgetArea(page.face.dock) == Qt.RightDockWidgetArea
    assert [table.horizontalHeaderItem(index).text() for index in range(table.columnCount())] == list(MARKER_COLUMNS)
    assert {button.text() for button in dock.findChildren(QPushButton) if button.isVisibleTo(dock)} == {
        "Refresh", "Measure marker points", "Export markers…", "Warnings…",
    }


def _visible_marker_scans(table):
    from cloudet.gui.mark.marker_observations import MARKER_COLUMNS

    scan_column = MARKER_COLUMNS.index("Scan")
    return {table.item(row, scan_column).text() for row in range(table.rowCount()) if not table.isRowHidden(row)}


def test_markers_show_only_the_open_scan_unless_requested(mark_window):
    stickers = mark_window.mark_page.stickers
    assert _visible_marker_scans(stickers.table) == {"scan_1"}
    stickers.all_scans.setChecked(True)
    assert _visible_marker_scans(stickers.table) == {"scan_1", "scan_2"}


def test_sorting_does_not_change_the_scan_filter(mark_window):
    from PySide6.QtCore import Qt

    from cloudet.gui.mark.marker_observations import MARKER_COLUMNS

    stickers = mark_window.mark_page.stickers
    stickers.all_scans.setChecked(True)
    stickers.all_scans.setChecked(False)
    stickers.table.sortItems(MARKER_COLUMNS.index("Scan"), Qt.DescendingOrder)
    assert _visible_marker_scans(stickers.table) == {"scan_1"}


def test_opening_another_scan_updates_the_marker_filter(mark_window):
    page = mark_window.mark_page
    page.scans.open_cloud_now("scan_2")
    assert _visible_marker_scans(page.stickers.table) == {"scan_2"}


def test_opening_a_marker_row_focuses_its_circle(mark_window):
    page = mark_window.mark_page
    page.scans.open_cloud_now("scan_2")
    circle = {"circle_index": 0, "name": "Test sticker", "center": [20, 20, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "reasons": ["circular_feature"]}
    plane_id = mark_window.project_state.mark.add_plane([0, 1, 2], fit={"circles": [circle]})
    table = page.stickers.table
    row = next(row for row in range(table.rowCount()) if table.item(row, 2).text() == "Test sticker")
    assert not table.isRowHidden(row)
    table.cellDoubleClicked.emit(row, 2)
    assert (page.edits.active_plane_id, page.edits.focus_kind, page.edits.circle_index) == (plane_id, "circle", 0)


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
    monkeypatch.setattr(host.browser.plane_actions, "save_all_planes", lambda: calls.append("save"))
    window.activateWindow()
    for count, widget in enumerate((host.window().view3d.plotter, host.browser.tree), 1):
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
    face = host.face.plot_widget
    mark_window.activateWindow()
    face.setFocus()
    qtbot.waitUntil(face.hasFocus)
    fit_marker = host.face.uv_fit_circle_btn
    fit_marker.setChecked(True)
    qtbot.keyClick(face, Qt.Key_Escape)
    assert not fit_marker.isChecked()


def test_mark_shows_the_scan_frame_with_its_project_paths(mark_window):
    window = mark_window
    assert window.pages.currentWidget() is window.view3d
    assert window.mark_page.isVisibleTo(window)
    assert window.view3d.plotter.width() >= window.width() / 4
    assert window.mark_path.text() == "Scan: scan_1"
    assert "registration/markers.json" in window.mark_path.toolTip()
    assert window.frame_label.text() == "frame: the scan's own (as exported)"


def test_mark_view_menu_reopens_the_markers_dock(mark_window):
    window = mark_window
    assert [action.text() for action in window.view_controls.menu.actions()
            if action.isEnabled() and not action.isSeparator()] == [
        "Hide Browser Pane", "Hide Plane Pane", "Hide Markers of this scan Pane", "Reset Workspace Layout",
    ]
    action = window.view_controls.actions["mark_markers"]
    assert action.text() == "Hide Markers of this scan Pane"
    dock = window.mark_page.stickers.dock
    assert dock.close()
    action.trigger()
    assert dock.isVisible()


@pytest.fixture
def mark_with_a_floating_face(qtbot, mark_window):
    face_dock = mark_window.mark_page.face.dock
    face_dock.setFloating(True)
    face_dock.move(100, 100)
    qtbot.waitUntil(face_dock.isFloating)
    return mark_window


def test_floating_face_only_shows_in_mark(mark_with_a_floating_face):
    from cloudet.gui.common import docks

    window = mark_with_a_floating_face
    face_dock = window.mark_page.face.dock
    window.set_workspace("register")
    assert not face_dock.isVisible()
    assert docks.layout_settings().contains("layout/mark")
    assert docks.layout_settings().contains("layout/register")
    window.set_workspace("mark")
    assert face_dock.isFloating() and face_dock.isVisible()


def test_resetting_mark_layout_leaves_the_register_layout(qtbot, mark_with_a_floating_face):
    from PySide6.QtCore import Qt

    from cloudet.gui.common import docks
    from cloudet.gui.window import ProjectWindow

    window = mark_with_a_floating_face
    window.set_workspace("register")
    window.set_workspace("mark")
    assert window.close()

    reopened = ProjectWindow(window.project_state.view.root)
    reopened.show()
    reopened.set_workspace("mark")
    qtbot.waitUntil(reopened.mark_page.face.dock.isFloating)
    reopened.view_controls.reset_action.trigger()
    assert not reopened.mark_page.face.dock.isFloating()
    assert reopened.dockWidgetArea(reopened.mark_page.stickers.dock) == Qt.BottomDockWidgetArea
    assert not docks.layout_settings().contains("layout/mark")
    assert docks.layout_settings().contains("layout/register")
    assert reopened.close()


def test_mark_reopens_the_scan_docks_in_a_saved_layout(mark_window):
    host = mark_window.mark_page
    host.face.dock.close()
    host.stickers.dock.close()

    mark_window.set_workspace("register")
    mark_window.set_workspace("mark")

    assert all(dock.isVisible() for dock in (host.browser.dock, host.face.dock, host.stickers.dock))


def test_opening_a_scan_restores_the_closed_tools(mark_window, qtbot):
    host = mark_window.mark_page
    host.face.dock.close()
    host.stickers.dock.close()
    qtbot.waitUntil(lambda: not host.window().job_queue.sequence.busy)
    assert host.face.dock.isHidden() and host.stickers.dock.isHidden()

    scan = next(host.browser.tree.topLevelItem(index) for index in range(host.browser.tree.topLevelItemCount())
                if host.browser.tree.topLevelItem(index).text(0) == "scan_2")
    host.browser.tree.itemDoubleClicked.emit(scan, 0)
    qtbot.waitUntil(lambda: host.state.open_scan == "scan_2")

    assert host.face.dock.isVisible() and host.stickers.dock.isVisible()


def test_leaving_a_clean_mark_does_not_prompt(mark_window, monkeypatch):
    def unexpected(dialog):
        pytest.fail(dialog.text())

    monkeypatch.setattr(mark_window.dialogs, "run", unexpected)
    mark_window.set_workspace("register")
    mark_window.set_workspace("mark")


@pytest.fixture
def cancelled_mark_exit(mark_window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    window = mark_window
    answers = iter((QMessageBox.Cancel, QMessageBox.Discard, QMessageBox.Save))
    prompts = []

    def reply(dialog):
        prompts.append(dialog.text())
        return next(answers)

    monkeypatch.setattr(window.dialogs, "run", reply)
    window.set_workspace("register")
    window.set_workspace("mark")
    window.project_state.mark.add_plane([0, 1, 2], name="to discard")
    window.ws_buttons["register"].click()
    return window, prompts


def test_cancelling_the_prompt_leaves_mark_active(cancelled_mark_exit):
    window, prompts = cancelled_mark_exit
    assert prompts == ["Save Mark changes before leaving?"]
    assert window.workspace == "mark" and window.ws_buttons["mark"].isChecked()
    assert window.mark_page.scans.has_dirty_planes()


@pytest.fixture
def discarded_mark_exit(cancelled_mark_exit):
    window, prompts = cancelled_mark_exit
    window.set_workspace("register")
    return window, prompts


def test_discarding_the_mark_edits_allows_register(discarded_mark_exit):
    window, _ = discarded_mark_exit
    assert window.workspace == "register" and not window.mark_page.scans.has_dirty_planes()
    assert not window.mark_page.edits.planes


@pytest.fixture
def sticker_saved_on_leaving_mark(discarded_mark_exit):
    window, prompts = discarded_mark_exit
    window.set_workspace("mark")
    circle = {"circle_index": 0, "name": "SAVED_MARK", "center": [20, 20, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "status": "ok", "reasons": ["circular_feature"],
              "dot": {"face_xyz": [20, 20, 0], "normal": [0, 0, 1], "height_mm": 0.2, "n_dot": 12}}
    window.project_state.mark.add_plane([0, 1, 2], fit={"circles": [circle]})
    window.set_workspace("register")
    assert prompts == ["Save Mark changes before leaving?"] * 3
    return window


def test_register_reads_the_sticker_saved_on_exit(sticker_saved_on_leaving_mark):
    from cloudet.data.markers import load_markers

    window = sticker_saved_on_leaving_mark
    assert not window.mark_page.scans.has_dirty_planes()
    markers = load_markers(window.project_state.view.root)
    assert any(row.marker == "SAVED_MARK" and row.kind == "sticker" for row in markers.observations)
    observations = window.register_panes.table
    observations.set_kind("sticker")
    assert any("SAVED_MARK" in observations.table.item(row, 3).text() for row in range(observations.table.rowCount()))


def test_returning_to_mark_reads_the_latest_registration(sticker_saved_on_leaving_mark):
    import json

    from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers

    window = sticker_saved_on_leaving_mark
    root = window.project_state.view.root
    markers = load_markers(root)
    save_markers(root, MarkerSet([*markers.observations, Observation("scan_1", "FROM_REGISTER", (0, 0, 0))]))
    transform_file = root / "registration" / "transforms.json"
    solution = read_project_json(transform_file)
    solution["created"] = "2026-12-03T03:00:00+00:00"
    transform_file.write_text(json.dumps(solution))
    window.set_workspace("mark")
    table = window.mark_page.stickers.table
    assert any(table.item(row, 2).text() == "FROM_REGISTER" for row in range(table.rowCount()))
    assert window.project_state.view.registration["created"] == solution["created"]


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
                  for pane in (host, host.browser.dock, host.face.dock, host.stickers.dock)
                  for button in pane.findChildren(QPushButton) if button.objectName() == "primaryBtn")
    assert blue == sorted(["Save All", "Export markers…", "Apply"])
    assert (host.browser.fit_btn.objectName(), host.settings_panel.apply_btn.objectName()) == ("secondaryBtn", "primaryBtn")
    # other roles keep their own look: the red Delete and the depth candidate arrows
    assert host.browser.delete_btn.objectName() == "dangerBtn"
    arrows = host.browser.depth_prev_btn, host.browser.depth_next_btn
    assert [b.objectName() for b in arrows] == ["depthArrow", "depthArrow"]
    assert host.face.uv_fit_circle_btn.isCheckable()  # its blue is the waiting state, kept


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
    tree = mark_window.mark_page.browser.tree
    assert tree.topLevelItemCount() == 2

    assert all(not tree.topLevelItem(index).icon(0).isNull() for index in range(tree.topLevelItemCount()))


def test_marker_actions_stay_outside_the_scrolling_table(mark_window):
    from PySide6.QtWidgets import QPushButton

    dock = mark_window.mark_page.stickers.dock
    table_area = dock.table
    names = {"Refresh", "Measure marker points", "Export markers…"}
    actions = [button for button in dock.findChildren(QPushButton) if button.text() in names]

    assert {button.text() for button in actions} == names
    assert all(not table_area.isAncestorOf(button) for button in actions)
