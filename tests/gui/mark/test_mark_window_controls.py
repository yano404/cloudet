from __future__ import annotations

from threading import Event

import numpy as np
from PySide6.QtWidgets import QMessageBox

from cloudet.data.layout import scan_dir
from cloudet.data.mark_planes.files import scan_plane_docs
from cloudet.gui.common.jobs import JobName
from cloudet.gui.mark import plane_actions
from cloudet.gui.window import ProjectWindow
import pytest
from tests.support.window_actions import headers, table_rows
from tests.support.photo_testbed import make_photo_window, mark_window, qapp


pytestmark = pytest.mark.rendering


def test_close_drops_late_display(mark_window, monkeypatch):
    """A late mark display result cannot draw after close."""
    host = mark_window.mark_page
    assert mark_window.close()
    assert host.closed

    def draw():
        pytest.fail("a late display result drew on the closed VTK view")

    monkeypatch.setattr(host.render_panel, "scene_geometry", draw)
    host.publish_view()


def test_loading_scan_blocks_close(mark_window, qtbot, monkeypatch):
    """Close during scan load leaves the window open."""
    from cloudet.gui.mark import scans

    read_cloud = scans.read_cloud_for_browser
    started, release = Event(), Event()

    def held_read(*args, **kwargs):
        started.set()
        assert release.wait(timeout=10)
        return read_cloud(*args, **kwargs)

    monkeypatch.setattr(scans, "read_cloud_for_browser", held_read)
    tree = mark_window.mark_page.browser.tree
    second = tree.model().index(1, 0)
    try:
        tree.doubleClicked.emit(second)
        qtbot.waitUntil(started.is_set)

        assert not mark_window.close()
        assert mark_window.isVisible()
        assert not mark_window.closed
    finally:
        release.set()
        qtbot.waitUntil(lambda: not mark_window.job_queue.sequence.busy)


def test_tools_surround_scan(mark_window):
    """Mark places the tools around the scan."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QPushButton

    from cloudet.gui.mark.marker_observations import MARKER_COLUMNS

    page = mark_window.mark_page
    dock = page.stickers.dock
    table = page.stickers.table
    assert dock.windowTitle() == "Markers"
    assert mark_window.dockWidgetArea(dock) == Qt.BottomDockWidgetArea
    assert mark_window.dockWidgetArea(page.face.dock) == Qt.RightDockWidgetArea
    assert headers(table) == list(MARKER_COLUMNS)
    assert {button.text() for button in dock.findChildren(QPushButton) if button.isVisibleTo(dock)} == {
        "Refresh", "Measure marker points", "Send markers to Register…", "Warnings…",
    }


def _visible_marker_scans(table):
    from cloudet.gui.mark.marker_observations import MARKER_COLUMNS

    scan_column = MARKER_COLUMNS.index("Scan")
    return {row[scan_column] for row in table_rows(table)}


def test_markers_default_to_open_scan(mark_window):
    """Markers show only the open scan unless requested."""
    stickers = mark_window.mark_page.stickers
    assert _visible_marker_scans(stickers.table) == {"scan_1"}
    stickers.all_scans.setChecked(True)
    assert _visible_marker_scans(stickers.table) == {"scan_1", "scan_2"}


def test_sort_keeps_scan_filter(mark_window):
    """Sorting does not change the scan filter."""
    from PySide6.QtCore import Qt

    from cloudet.gui.mark.marker_observations import MARKER_COLUMNS

    stickers = mark_window.mark_page.stickers
    stickers.all_scans.setChecked(True)
    stickers.all_scans.setChecked(False)
    stickers.table.sortByColumn(MARKER_COLUMNS.index("Scan"), Qt.DescendingOrder)
    assert _visible_marker_scans(stickers.table) == {"scan_1"}


def test_filter_follows_open_scan(mark_window):
    """Opening another scan updates the marker filter."""
    page = mark_window.mark_page
    page.scans.open_cloud_now("scan_2")
    assert _visible_marker_scans(page.stickers.table) == {"scan_2"}


def test_marker_row_focuses_circle(mark_window):
    """Opening a marker row focuses its circle."""
    page = mark_window.mark_page
    page.scans.open_cloud_now("scan_2")
    circle = {"circle_index": 0, "name": "Test sticker", "center": [20, 20, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "reasons": ["circular_feature"]}
    plane_id = mark_window.project_state.mark.add_plane([0, 1, 2], fit={"circles": [circle]})
    table = page.stickers.table
    model = table.model()
    index = next(model.index(row, 2) for row in range(model.rowCount())
                 if model.index(row, 2).data() == "Test sticker")
    table.doubleClicked.emit(index)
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


def test_save_shortcut_follows_workspace(mark_window, qtbot):
    """Save shortcut follows mark workspace."""
    from PySide6.QtCore import Qt

    window = mark_window
    host = window.mark_page
    calls = []
    action = host.browser.save_planes
    action.setEnabled(True)
    action.triggered.disconnect()

    action.triggered.connect(lambda: calls.append("save"))
    window.activateWindow()
    for count, widget in enumerate((host.window().view3d.plotter, host.browser.tree), 1):
        widget.setFocus()
        qtbot.waitUntil(widget.hasFocus)
        qtbot.keyClick(widget, Qt.Key_S, Qt.ControlModifier)
        assert calls == ["save"] * count
    window.set_workspace("register")
    qtbot.keyClick(window, Qt.Key_S, Qt.ControlModifier)
    assert calls == ["save", "save"]


def test_escape_cancels_marker_fit(mark_window, qtbot):
    """Escape cancels marker fitting in face."""
    from PySide6.QtCore import Qt

    host = mark_window.mark_page
    face = host.face.plots.widget
    mark_window.activateWindow()
    face.setFocus()
    qtbot.waitUntil(face.hasFocus)
    fit_marker = host.face.uv_fit_circle_btn
    fit_marker.setChecked(True)
    qtbot.keyClick(face, Qt.Key_Escape)
    assert not fit_marker.isChecked()


def test_frame_names_the_open_scan(mark_window):
    """The scan frame identifies the scan and its exported coordinates."""
    window = mark_window
    assert window.pages.currentWidget() is window.view3d
    assert window.mark_page.isVisibleTo(window)
    assert window.view3d.plotter.width() >= window.width() / 4
    assert window.context_label.text() == "Scan: scan_1"
    assert not window.context_label.toolTip()
    assert window.frame_label.text() == "frame: the scan's own (as exported)"


def test_view_menu_restores_markers(mark_window):
    """Mark view menu reopens the markers dock."""
    window = mark_window
    assert [action.text() for action in window.view_controls.menu.actions()
            if action.isVisible() and not action.isSeparator()] == [
        "Hide Browser Pane", "Hide Plane Pane", "Hide Markers Pane", "Reset Workspace Layout",
    ]
    action = window.view_controls.actions["mark_markers"]
    assert action.text() == "Hide Markers Pane"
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


def test_reset_layout_keeps_register_layout(qtbot, mark_with_a_floating_face):
    """Resetting mark layout leaves the register layout."""
    from PySide6.QtCore import Qt

    from cloudet.gui.common import docks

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


def test_hidden_panes_stay_closed(mark_window):
    """A saved layout with closed panes offers the View menu."""

    root = mark_window.project_state.view.root
    for name in mark_window.dockset.names_of("mark"):
        mark_window.dockset.docks[name].close()

    assert mark_window.close()
    reopened = ProjectWindow(root)
    reopened.show()
    reopened.set_workspace("mark")

    prompt = reopened.mark_view.presentation.prompt.widget
    assert prompt.isVisible() and "View menu" in prompt.text()
    reopened.view_controls.actions["mark_browser"].trigger()
    assert prompt.isHidden()
    assert reopened.close()


def test_scan_respects_closed_panes(mark_window, qtbot):
    """Opening a scan preserves the pane visibility."""
    host = mark_window.mark_page
    host.face.dock.close()
    host.stickers.dock.close()
    qtbot.waitUntil(lambda: not host.window().job_queue.sequence.busy)
    assert host.face.dock.isHidden() and host.stickers.dock.isHidden()

    model = host.browser.tree.model()
    scan = next(model.index(row, 0) for row in range(model.rowCount())
                if model.index(row, 0).data() == "scan_2")
    host.browser.tree.doubleClicked.emit(scan)
    qtbot.waitUntil(lambda: host.state.open_scan == "scan_2")

    assert host.face.dock.isHidden() and host.stickers.dock.isHidden()


def test_clean_mark_leaves_without_prompt(mark_window, monkeypatch):
    """Leaving a clean mark does not prompt."""
    def unexpected(dialog):
        pytest.fail(dialog.text())

    monkeypatch.setattr(mark_window.dialogs, "run", unexpected)
    mark_window.set_workspace("register")
    mark_window.set_workspace("mark")


@pytest.fixture
def cancelled_mark_exit(mark_window, monkeypatch):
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
    window.toolbar.commands["register"].trigger()
    return window, prompts


def test_cancel_leave_keeps_mark(cancelled_mark_exit):
    """Cancelling the prompt leaves mark active."""
    window, prompts = cancelled_mark_exit
    assert prompts == ["Save Mark changes before leaving?"]
    assert window.workspace == "mark" and window.toolbar.commands["mark"].isChecked()
    assert window.mark_page.scans.has_dirty_planes()


@pytest.fixture
def discarded_mark_exit(cancelled_mark_exit):
    window, prompts = cancelled_mark_exit
    window.set_workspace("register")
    return window, prompts


def test_discard_allows_register(discarded_mark_exit):
    """Discarding the mark edits allows register."""
    window, _ = discarded_mark_exit
    assert window.workspace == "register" and not window.mark_page.scans.has_dirty_planes()
    assert not window.mark_page.edits.planes


@pytest.fixture
def held_plane_fit(mark_window, qtbot, monkeypatch):
    window = mark_window
    page = window.mark_page
    qtbot.waitUntil(lambda: len(page.state.full_points) > 0)
    rows = np.flatnonzero(page.state.full_points[:, 2] == 0.0)
    window.project_state.mark.add_plane(rows)
    started, release = Event(), Event()
    calculate = plane_actions.fit_plane

    def hold(*args, **kwargs):
        started.set()
        assert release.wait(10)
        return calculate(*args, **kwargs)

    monkeypatch.setattr(plane_actions, "fit_plane", hold)
    try:
        yield window, started, release
    finally:
        release.set()
        qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)


def test_fit_holds_workspace(held_plane_fit, qtbot):
    window, started, _ = held_plane_fit
    window.mark_page.browser.fit_plane.trigger()
    qtbot.waitUntil(started.is_set)

    window.set_workspace("register")

    assert window.workspace == "mark"


def test_exit_saves_the_fitted_plane(held_plane_fit, qtbot, monkeypatch):
    window, started, release = held_plane_fit
    monkeypatch.setattr(window.dialogs, "run", lambda _question: QMessageBox.Save)
    window.set_workspace("register")
    qtbot.waitUntil(started.is_set)
    assert window.workspace == "mark"

    release.set()
    qtbot.waitUntil(lambda: window.workspace == "register")

    folder = scan_dir(window.project_state.view.root, window.mark_page.state.open_scan)
    planes, _ = scan_plane_docs(folder)
    assert planes[0]["fit"]["plane"] is not None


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


def test_register_reads_sticker_on_exit(sticker_saved_on_leaving_mark):
    """Register reads the sticker saved on exit."""
    from cloudet.data.markers import load_markers

    window = sticker_saved_on_leaving_mark
    assert not window.mark_page.scans.has_dirty_planes()
    markers = load_markers(window.project_state.view.root)
    assert any(row.marker == "SAVED_MARK" and row.kind == "sticker" for row in markers.observations)
    observations = window.register_panes.table
    observations.set_kind("sticker")
    model = observations.table.model()
    assert any("SAVED_MARK" in model.index(row, 3).data() for row in range(model.rowCount()))


def test_mark_keeps_saved_snapshot(sticker_saved_on_leaving_mark):
    """A direct file edit is read by the next window."""
    from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers

    window = sticker_saved_on_leaving_mark
    root = window.project_state.view.root
    markers = load_markers(root)
    save_markers(root, MarkerSet([*markers.observations, Observation("scan_1", "FROM_REGISTER", (0, 0, 0))]))
    window.set_workspace("mark")
    table = window.mark_page.stickers.table
    assert all(row[2] != "FROM_REGISTER" for row in table_rows(table))
    assert window.close()

    reopened = ProjectWindow(root)
    reopened.show()
    reopened.set_workspace("mark")
    reopened.mark_page.scans.open_cloud_now("scan_1")
    table = reopened.mark_page.stickers.table
    assert any(row[2] == "FROM_REGISTER" for row in table_rows(table))
    assert reopened.close()


def test_register_waits_for_mark_edit(mark_window, qtbot):
    """Register job waits for the mark edit."""
    window = mark_window
    results = []
    with window.job_queue.editing():
        window.job_queue.submit(JobName.CHECK, lambda _cancelled: "complete", results.append)
        qtbot.waitUntil(lambda: not window.job_queue.active[JobName.CHECK].isRunning())
        assert results == []
    qtbot.waitUntil(lambda: results == ["complete"])


def test_save_buttons_use_native_style(mark_window):
    """Mark leaves ordinary button styles to the platform."""
    host = mark_window.mark_page
    for button in (host.browser.save_all_btn, host.stickers.export_button, host.settings_panel.apply_btn):
        assert not button.objectName()
        assert not button.styleSheet()


def test_workspace_switch_keeps_native_view(mark_window):
    """Switching workspaces keeps the native view."""
    viewport = mark_window.view3d
    plotter = viewport.plotter

    mark_window.set_workspace("register")
    assert viewport.plotter is plotter
    mark_window.set_workspace("mark")

    assert mark_window.pages.currentWidget() is viewport
    assert viewport.plotter is plotter


def test_browser_shows_scan_dots(mark_window):
    """Browser shows a dot beside each scan."""
    tree = mark_window.mark_page.browser.tree
    from PySide6.QtCore import Qt

    model = tree.model()
    assert model.rowCount() == 2
    assert all(not model.index(row, 0).data(Qt.DecorationRole).isNull() for row in range(model.rowCount()))


def test_marker_actions_avoid_table_scroll(mark_window):
    """Marker actions stay outside the scrolling table."""
    from PySide6.QtWidgets import QPushButton

    stickers = mark_window.mark_page.stickers
    dock = stickers.dock
    table_area = stickers.table
    names = {"Refresh", "Measure marker points", "Send markers to Register…"}
    actions = [button for button in dock.findChildren(QPushButton) if button.text() in names]

    assert {button.text() for button in actions} == names
    assert all(not table_area.isAncestorOf(button) for button in actions)
