"""The old Mark panels running inside the new window."""

from __future__ import annotations

import pytest

from photo_testbed import make_photo_window, mark_window, qapp  # noqa: F401 - fixtures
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
    gid = host.outer.project_state.mark.add_group([0, 1, 2], fit={"circles": [circle]})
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

    mark_window.mark_page.scan_import.add_files_action.trigger()

    assert "PLY truncated" in mark_window.statusBar().currentMessage()
    assert catalog.read_bytes() == before


def test_save_shortcut_follows_mark_workspace(mark_window, qtbot, monkeypatch):
    from PySide6.QtCore import Qt

    window = mark_window
    host = window.mark_page
    calls = []
    monkeypatch.setattr(host.groups_panel, "save_all_groups", lambda: calls.append("save"))
    window.activateWindow()
    for count, widget in enumerate((host.outer.view3d.plotter, host.groups_panel.tree), 1):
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
    from cloudet.gui.window import NewWindow
    win = mark_window
    host = win.mark_page
    assert win.pages.currentWidget() is win.view3d
    assert host.isVisibleTo(win)
    assert host.outer.view3d.plotter.width() >= win.width() / 4
    assert win.mark_path.text() == "Mark · scans/scan_1/ · registration/markers.json"
    assert win.frame_label.text() == "frame: the scan's own (as exported)"
    assert [a.text() for a in win.view_menu.actions() if a.isVisible() and not a.isSeparator()] == [
        "Browser", "Face", "Markers of this scan", "Reset layout",
    ]
    action = win.menu_actions["mark_markers"]
    assert action.text() == "Markers of this scan"
    assert host.stickers.dock.close()
    action.trigger()
    assert host.stickers.dock.isVisible()
    host.uv_panel.dock.setFloating(True)
    host.uv_panel.dock.move(100, 100)
    qtbot.waitUntil(host.uv_panel.dock.isFloating)
    win.set_workspace("register")
    assert not host.uv_panel.dock.isVisible()
    assert docks.layout_settings().contains("layout/mark")
    assert docks.layout_settings().contains("layout/register")
    win.set_workspace("mark")
    assert host.uv_panel.dock.isFloating() and host.uv_panel.dock.isVisible()
    assert win.close()

    again = NewWindow(win.project_state.view.root)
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
    qtbot.waitUntil(lambda: not host.outer.job_queue.sequence.busy)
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

    win = mark_window
    host = win.mark_page
    answers = iter((QMessageBox.Cancel, QMessageBox.Discard, QMessageBox.Save))
    prompts = []

    def reply(dlg):
        prompts.append(dlg.text())
        return next(answers)

    monkeypatch.setattr(win, "run_dialog", reply)
    win.set_workspace("register")
    win.set_workspace("mark")
    assert not prompts
    host.outer.project_state.mark.add_group([0, 1, 2], name="to discard")
    win.ws_buttons["register"].click()
    assert win.workspace == "mark" and win.ws_buttons["mark"].isChecked()
    assert host.scans_panel.has_dirty_groups()
    win.set_workspace("register")
    assert win.workspace == "register" and not host.scans_panel.has_dirty_groups()
    assert not host.edits.groups

    win.set_workspace("mark")
    circle = {"circle_index": 0, "name": "SAVED_MARK", "center": [20, 20, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "status": "ok", "reasons": ["circular_feature"],
              "dot": {"face_xyz": [20, 20, 0], "normal": [0, 0, 1], "height_mm": 0.2, "n_dot": 12}}
    host.outer.project_state.mark.add_group([0, 1, 2], fit={"circles": [circle]})
    win.set_workspace("register")
    assert prompts == ["Save Mark changes before leaving?"] * 3
    assert not host.scans_panel.has_dirty_groups()
    markers = load_markers(win.project_state.view.root)
    assert any(o.marker == "SAVED_MARK" and o.kind == "sticker" for o in markers.observations)
    win.register_panes.table.set_kind("sticker")
    assert any("SAVED_MARK" in win.register_panes.table.table.item(row, 3).text() for row in range(win.register_panes.table.table.rowCount()))

    save_markers(win.project_state.view.root, MarkerSet([*markers.observations, Observation("scan_1", "FROM_REGISTER", (0, 0, 0))]))
    transform_file = win.project_state.view.root / "registration" / "transforms.json"
    solution = read_project_json(transform_file)
    solution["created"] = "2026-12-03T03:00:00+00:00"
    transform_file.write_text(json.dumps(solution))
    win.set_workspace("mark")
    table = host.stickers.table
    assert any(table.item(row, 2).text() == "FROM_REGISTER" for row in range(table.rowCount()))
    assert host.outer.project_state.view.registration["created"] == solution["created"]


def _saved_sticker(win):
    from cloudet.data.markers import load_markers

    host = win.mark_page
    circle = {"circle_index": 0, "name": "SAVED_MARK", "center": [20, 20, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "status": "ok", "reasons": ["circular_feature"],
              "dot": {"face_xyz": [20, 20, 0], "normal": [0, 0, 1], "height_mm": 0.2, "n_dot": 12}}
    gid = host.outer.project_state.mark.add_group([0, 1, 2], fit={"circles": [circle]})
    host.stickers.save_all_scans()
    assert any(o.marker == "SAVED_MARK" for o in load_markers(win.project_state.view.root).observations)
    return gid


@pytest.mark.parametrize("retry_from", ["workspace", "save_all"])
def test_failed_sticker_export_remains_pending(mark_window, monkeypatch, retry_from):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.data.store import load_group_doc
    from cloudet.data.markers import load_markers
    from cloudet.gui.mark import sticker_panel as scans_panel

    win = mark_window
    host = win.mark_page
    stickers = host.stickers
    gid = _saved_sticker(win)
    host.groups_panel.delete_circles([(gid, 0)])
    export = scans_panel.export_markers
    prompts = []

    def fail_once(*args, **kwargs):
        monkeypatch.setattr(scans_panel, "export_markers", export)
        raise PermissionError("registration not writable")

    def save(box):
        prompts.append(box.text())
        return QMessageBox.Save

    monkeypatch.setattr(scans_panel, "export_markers", fail_once)
    monkeypatch.setattr(win, "run_dialog", save)
    win.raise_errors = False
    win.ws_buttons["register"].click()
    assert win.workspace == "mark" and stickers.export_pending and not host.scans_panel.has_dirty_groups()
    assert "Sticker export still pending" in win.errors[-1]
    assert not load_group_doc(host.state.project_dir, gid)["fit"].get("circles")
    assert any(o.marker == "SAVED_MARK" for o in load_markers(win.project_state.view.root).observations)
    for box in win.findChildren(QMessageBox):
        box.close()

    if retry_from == "save_all":
        host.groups_panel.save_all_btn.click()
    win.ws_buttons["register"].click()
    assert win.workspace == "register" and not stickers.export_pending
    assert len(prompts) == (2 if retry_from == "workspace" else 1)
    if retry_from == "workspace":
        assert prompts[-1].startswith("Sticker export is still pending")
    assert not any(o.marker == "SAVED_MARK" for o in load_markers(win.project_state.view.root).observations)


def _close_without_retry(win):
    """Release the window while keeping the simulated failure on disk."""
    with pytest.MonkeyPatch.context() as cleanup:
        if win.mark_page is not None:
            cleanup.setattr(win.mark_page, "confirm_leave", lambda **kwargs: True)
        assert win.close()


@pytest.fixture
def mark_export_window(mark_window):
    try:
        yield mark_window
    finally:
        if not mark_window.closed:
            _close_without_retry(mark_window)


def _assert_deleted_sticker_is_out_of_register(win):
    from cloudet.register.adjustment_inputs import adjustment_inputs

    assert win.project_state.view.settings.registration.use_stickers
    inputs = adjustment_inputs(win.project_state.view.root, win.project_state.view.settings.registration)
    assert inputs.markers is not None
    assert all(o.marker != "SAVED_MARK" for o in inputs.markers.observations)
    assert any(o.marker == "T1" for o in inputs.markers.observations)


def test_unreadable_group_keeps_its_scan_pending_until_repaired(mark_export_window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.data.store import load_group_doc
    from cloudet.data.markers import load_markers

    win = mark_export_window
    host = win.mark_page
    gid = _saved_sticker(win)
    broken_id = host.outer.project_state.mark.add_group([3, 4, 5], name="unreadable group", fit={"planes": []})
    host.stickers.save_all_scans()
    broken_indices = host.state.project_dir / "groups" / load_group_doc(host.state.project_dir, broken_id)["indices_file"]
    original = broken_indices.read_bytes()
    damaged = b"not a NumPy indices file"
    broken_indices.write_bytes(damaged)
    # Group loading schedules its own modal integrity warning for the next Qt event.
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: QMessageBox.Ok)
    host.outer.project_state.mark.discard("scan_1")
    assert broken_id in host.outer.project_state.mark.doc("scan_1").unreadable
    host.groups_panel.delete_circles([(gid, 0)])
    monkeypatch.setattr(win, "run_dialog", lambda _dialog: QMessageBox.Save)

    win.raise_errors = False
    win.ws_buttons["register"].click()
    assert win.workspace == "mark"
    assert not load_group_doc(host.state.project_dir, gid)["fit"].get("circles")
    assert broken_indices.read_bytes() == damaged
    assert any(o.marker == "SAVED_MARK" for o in load_markers(win.project_state.view.root).observations)

    for box in win.findChildren(QMessageBox):
        box.close()

    broken_indices.write_bytes(original)
    host.outer.project_state.mark.discard("scan_1")
    assert not host.outer.project_state.mark.doc("scan_1").unreadable
    win.raise_errors = True
    assert host.groups_panel.save_all_btn.isEnabled()
    host.groups_panel.save_all_btn.click()
    win.ws_buttons["register"].click()
    assert win.workspace == "register"
    _assert_deleted_sticker_is_out_of_register(win)


def test_register_refuses_pending_stickers_after_reopening(mark_export_window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.gui.common.job_queue import JobQueue
    from cloudet.gui.window import NewWindow
    from cloudet.data.store import load_group_doc
    from cloudet.data.markers import load_markers
    from cloudet.gui.mark import sticker_panel as scans_panel
    from cloudet.gui.common.errors import UserError

    win = mark_export_window
    host = win.mark_page
    gid = _saved_sticker(win)
    host.groups_panel.delete_circles([(gid, 0)])

    def fail_export(*args, **kwargs):
        raise PermissionError("registration not writable")

    with monkeypatch.context() as failure:
        failure.setattr(scans_panel, "export_markers", fail_export)
        with pytest.raises(UserError, match="Sticker export still pending"):
            host.stickers.save_all_scans()
        assert not load_group_doc(host.state.project_dir, gid)["fit"].get("circles")
        assert any(o.marker == "SAVED_MARK" for o in load_markers(win.project_state.view.root).observations)
        _close_without_retry(win)

    started = []
    monkeypatch.setattr(JobQueue, "submit", lambda _queue, name, _fn, _done, **_inputs: started.append(name))
    reopened = NewWindow(win.project_state.view.root)
    monkeypatch.setattr(reopened, "run_dialog", lambda dialog: pytest.fail(f"unexpected dialog: {dialog.text()}"))
    try:
        assert reopened.workspace == "register"
        reopened.guard(reopened.registration.run_precheck)
        reopened.guard(reopened.registration.adjust)
        assert not {"precheck", "adjust"}.intersection(started)
        messages = " ".join([*reopened.errors, reopened.statusBar().currentMessage()]).lower()
        assert "sticker" in messages and "export" in messages
        for box in reopened.findChildren(QMessageBox):
            box.close()

        reopened.set_workspace("mark")
        reopened.raise_errors = True
        assert reopened.mark_page.groups_panel.save_all_btn.isEnabled()
        reopened.mark_page.groups_panel.save_all_btn.click()
        reopened.set_workspace("register")
        assert reopened.workspace == "register"
        _assert_deleted_sticker_is_out_of_register(reopened)

        reopened.registration.run_precheck()
        assert "precheck" in started
    finally:
        _close_without_retry(reopened)


def test_save_all_saves_the_deletion_of_the_last_group(mark_export_window):
    from cloudet.data.store import load_group_doc

    window = mark_export_window
    group_id = _saved_sticker(window)
    browser = window.mark_page.groups_panel
    browser.tree.setCurrentItem(browser.tree.topLevelItem(0).child(0))
    browser.delete_btn.click()

    assert browser.save_all_btn.isEnabled()
    browser.save_all_btn.click()
    assert load_group_doc(window.mark_page.state.project_dir, group_id) is None
    assert not browser.save_all_btn.isEnabled()


@pytest.fixture
def picked_in_first_scan(qapp, qtbot, tmp_path):
    """Pick a plane in a dense cloud, then open a scan without groups."""
    import numpy as np

    from cloudet.core.plyio import write_ply_xyz
    from photo_testbed import project_walls, write_photo_project
    from register_testbed import project_window

    project = write_photo_project(tmp_path)
    points = project_walls(110, 2.0)
    points += np.random.default_rng(34).normal(0, 0.02, points.shape)
    write_ply_xyz(project / "ply" / "scan_1.ply", points)

    with project_window(project) as window:
        window.show()
        window.set_workspace("mark")
        mark = window.mark_page
        try:
            qtbot.waitUntil(mark.isVisible)
            browser = mark.groups_panel
            mark.settings_panel.s_radius.setValue(22)
            mark.settings_panel.apply_btn.click()
            browser.snap_front_cb.setChecked(False)
            browser.pick_point((1000, 100, 100))
            qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
            assert len(mark.edits.groups) == 1

            second_scan = browser.tree.topLevelItem(1)
            browser.tree.itemDoubleClicked.emit(second_scan, 0)
            qtbot.waitUntil(lambda: mark.state.open_scan == "scan_2" and not window.job_queue.sequence.busy)
            yield mark
        finally:
            _close_without_retry(window)


def test_save_all_is_available_when_another_scan_has_edits(picked_in_first_scan):
    browser = picked_in_first_scan.groups_panel
    assert browser.save_all_btn.isEnabled()
    browser.save_all_btn.click()
    assert not browser.save_all_btn.isEnabled()


def test_dirty_badge_stays_with_the_edited_scan(picked_in_first_scan):
    tree = picked_in_first_scan.groups_panel.tree
    badges = {tree.topLevelItem(row).text(0).split()[0] for row in range(tree.topLevelItemCount())
              if "dirty" in tree.topLevelItem(row).text(1)}
    assert badges == {"scan_1"}


def test_save_all_retries_sticker_export_after_the_last_group_is_deleted(mark_export_window, monkeypatch):
    from cloudet.data.store import load_group_doc
    from cloudet.data.markers import load_markers
    from cloudet.gui.mark import sticker_panel as scans_panel
    from cloudet.gui.common.errors import UserError

    win = mark_export_window
    host = win.mark_page
    gid = _saved_sticker(win)
    assert len(host.edits.groups) == 1
    host.groups_panel.delete_groups([gid])

    def fail_export(*args, **kwargs):
        raise PermissionError("registration not writable")

    with monkeypatch.context() as failure:
        failure.setattr(scans_panel, "export_markers", fail_export)
        with pytest.raises(UserError, match="Sticker export still pending"):
            host.stickers.save_all_scans()

    assert not host.edits.groups and not host.scans_panel.has_dirty_groups()
    assert load_group_doc(host.state.project_dir, gid) is None
    assert any(o.marker == "SAVED_MARK" for o in load_markers(win.project_state.view.root).observations)
    assert host.groups_panel.save_all_btn.isEnabled()
    host.groups_panel.save_all_btn.click()
    win.set_workspace("register")
    assert win.workspace == "register"
    _assert_deleted_sticker_is_out_of_register(win)


def test_window_close_saves_groups_and_exports_stickers(mark_window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.data.store import load_group_doc
    from cloudet.data.markers import load_markers

    win = mark_window
    host = win.mark_page
    gid = _saved_sticker(win)
    host.groups_panel.delete_circles([(gid, 0)])
    decisions = iter((QMessageBox.Cancel, QMessageBox.Save))
    monkeypatch.setattr(win, "run_dialog", lambda box: next(decisions))
    assert not win.close()
    assert not win.closed
    assert win.close()
    assert win.closed and not host.scans_panel.has_dirty_groups()
    assert not load_group_doc(host.state.project_dir, gid)["fit"].get("circles")
    assert not any(o.marker == "SAVED_MARK" for o in load_markers(win.project_state.view.root).observations)


def test_register_job_waits_for_the_mark_edit(mark_window, qtbot):
    win = mark_window
    results = []
    with win.job_queue.editing():
        win.job_queue.submit("test", lambda _cancelled: "complete", results.append)
        qtbot.waitUntil(lambda: not win.job_queue.active["test"].isRunning())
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
