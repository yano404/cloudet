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
    host.plotter.setFocus()
    qapp.processEvents()
    assert not host.isWindow() and host.plotter.hasFocus()
    QTest.keyClick(host.plotter, Qt.Key_S, Qt.ControlModifier)
    assert calls == ["save"]
    host.tree.setFocus()
    qapp.processEvents()
    QTest.keyClick(host.tree, Qt.Key_S, Qt.ControlModifier)
    assert calls == ["save", "save"]

    face = host.uv_panel._uv_glw
    face.setFocus()
    qapp.processEvents()
    btn = host.uv_panel.uv_fit_circle_btn
    btn.setChecked(True)
    QTest.keyClick(face, Qt.Key_Escape)
    assert not btn.isChecked()

    win.set_workspace("register")
    QTest.keyClick(win, Qt.Key_S, Qt.ControlModifier)
    assert calls == ["save", "save"]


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
    assert host.geometry() == win.pages.contentsRect()
    assert host.plotter.width() >= win.width() / 4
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
    import json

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
    transform_file = win.project_root / "registration" / "transforms.json"
    solution = json.loads(transform_file.read_text())
    solution["created"] = "2026-12-03T03:00:00+00:00"
    transform_file.write_text(json.dumps(solution))
    win.set_workspace("mark")
    table = host.scans_panel.mk_table
    assert any(table.item(row, 2).text() == "FROM_REGISTER" for row in range(table.rowCount()))
    assert host.registration_doc["created"] == solution["created"]


def _saved_sticker(win):
    from cloudet.registration.markers import load_markers

    host = win.mark_host
    circle = {"circle_index": 0, "name": "SAVED_MARK", "center": [20, 20, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "status": "ok", "reasons": ["circular_feature"],
              "dot": {"face_xyz": [20, 20, 0], "normal": [0, 0, 1], "height_mm": 0.2, "n_dot": 12}}
    gid = host.model.add_group([0, 1, 2], fit={"circles": [circle]})
    host.scans_panel.ms_save_all_scans()
    assert any(o.marker == "SAVED_MARK" for o in load_markers(win.project_root).observations)
    return gid


@pytest.mark.parametrize("retry_from", ["workspace", "save_all"])
def test_failed_sticker_export_remains_pending(mark_window, monkeypatch, retry_from):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.project import load_group_doc
    from cloudet.registration.markers import load_markers
    from cloudet.ui import scans_panel

    win = mark_window
    host = win.mark_host
    scans = host.scans_panel
    gid = _saved_sticker(win)
    host.groups_panel._delete_circles([(gid, 0)])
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
    assert win.workspace == "mark" and scans.export_pending and not scans.ms_dirty()
    assert "Sticker export still pending" in win.errors[-1]
    assert not load_group_doc(host.project_dir, gid)["fit"].get("circles")
    assert any(o.marker == "SAVED_MARK" for o in load_markers(win.project_root).observations)
    for box in win.findChildren(QMessageBox):
        box.close()

    if retry_from == "save_all":
        host.save_all_btn.click()
    win.ws_buttons["register"].click()
    assert win.workspace == "register" and not scans.export_pending
    assert len(prompts) == (2 if retry_from == "workspace" else 1)
    if retry_from == "workspace":
        assert prompts[-1].startswith("Sticker export is still pending")
    assert not any(o.marker == "SAVED_MARK" for o in load_markers(win.project_root).observations)


def _close_without_retry(win):
    """Release the window while keeping the simulated failure on disk."""
    with pytest.MonkeyPatch.context() as cleanup:
        if win.mark_host is not None:
            cleanup.setattr(win.mark_host, "confirm_leave", lambda **kwargs: True)
        assert win.close()


@pytest.fixture
def mark_export_window(mark_window):
    try:
        yield mark_window
    finally:
        if not mark_window.closed:
            _close_without_retry(mark_window)


def _assert_deleted_sticker_is_out_of_register(win):
    from cloudet.registration.inputs import adjustment_inputs

    assert win.settings.registration.use_stickers
    inputs = adjustment_inputs(win.project_root, win.settings.registration)
    assert inputs.markers is not None
    assert all(o.marker != "SAVED_MARK" for o in inputs.markers.observations)
    assert any(o.marker == "T1" for o in inputs.markers.observations)


def test_unreadable_group_keeps_its_scan_pending_until_repaired(mark_export_window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.project import load_group_doc
    from cloudet.registration.markers import load_markers

    win = mark_export_window
    host = win.mark_host
    gid = _saved_sticker(win)
    broken_id = host.model.add_group([3, 4, 5], name="unreadable group", fit={"planes": []})
    host.scans_panel.ms_save_all_scans()
    broken_indices = host.project_dir / "groups" / load_group_doc(host.project_dir, broken_id)["indices_file"]
    original = broken_indices.read_bytes()
    damaged = b"not a NumPy indices file"
    broken_indices.write_bytes(damaged)
    # Group loading schedules its own modal integrity warning for the next Qt event.
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: QMessageBox.Ok)
    host.model.discard("scan_1")
    assert broken_id in host.model.doc("scan_1").unreadable
    host.groups_panel._delete_circles([(gid, 0)])
    monkeypatch.setattr(win, "run_dialog", lambda _dialog: QMessageBox.Save)

    win.raise_errors = False
    win.ws_buttons["register"].click()
    assert win.workspace == "mark"
    assert not load_group_doc(host.project_dir, gid)["fit"].get("circles")
    assert broken_indices.read_bytes() == damaged
    assert any(o.marker == "SAVED_MARK" for o in load_markers(win.project_root).observations)

    for box in win.findChildren(QMessageBox):
        box.close()

    broken_indices.write_bytes(original)
    host.model.discard("scan_1")
    assert not host.model.doc("scan_1").unreadable
    win.raise_errors = True
    assert host.save_all_btn.isEnabled()
    host.save_all_btn.click()
    win.ws_buttons["register"].click()
    assert win.workspace == "register"
    _assert_deleted_sticker_is_out_of_register(win)


def test_register_refuses_pending_stickers_after_reopening(mark_export_window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.app2.window import NewWindow
    from cloudet.project import load_group_doc
    from cloudet.registration.markers import load_markers
    from cloudet.ui import scans_panel
    from cloudet.ui.errors import UserError

    win = mark_export_window
    host = win.mark_host
    gid = _saved_sticker(win)
    host.groups_panel._delete_circles([(gid, 0)])

    def fail_export(*args, **kwargs):
        raise PermissionError("registration not writable")

    with monkeypatch.context() as failure:
        failure.setattr(scans_panel, "export_markers", fail_export)
        with pytest.raises(UserError, match="Sticker export still pending"):
            host.scans_panel.ms_save_all_scans()
        assert not load_group_doc(host.project_dir, gid)["fit"].get("circles")
        assert any(o.marker == "SAVED_MARK" for o in load_markers(win.project_root).observations)
        _close_without_retry(win)

    started = []
    monkeypatch.setattr(NewWindow, "_start", lambda _win, name, _fn, _done: started.append(name))
    reopened = NewWindow(win.project_root)
    monkeypatch.setattr(reopened, "run_dialog", lambda dialog: pytest.fail(f"unexpected dialog: {dialog.text()}"))
    try:
        assert reopened.workspace == "register"
        reopened.guard(reopened.run_precheck)
        reopened.guard(reopened.adjust)
        assert not {"precheck", "adjust"}.intersection(started)
        messages = " ".join([*reopened.errors, reopened.statusBar().currentMessage()]).lower()
        assert "sticker" in messages and "export" in messages
        for box in reopened.findChildren(QMessageBox):
            box.close()

        reopened.set_workspace("mark")
        reopened.raise_errors = True
        assert reopened.mark_host.save_all_btn.isEnabled()
        reopened.mark_host.save_all_btn.click()
        reopened.set_workspace("register")
        assert reopened.workspace == "register"
        _assert_deleted_sticker_is_out_of_register(reopened)

        reopened.run_precheck()
        assert "precheck" in started
    finally:
        _close_without_retry(reopened)


def test_save_all_retries_sticker_export_after_the_last_group_is_deleted(mark_export_window, monkeypatch):
    from cloudet.project import load_group_doc
    from cloudet.registration.markers import load_markers
    from cloudet.ui import scans_panel
    from cloudet.ui.errors import UserError

    win = mark_export_window
    host = win.mark_host
    gid = _saved_sticker(win)
    assert len(host.groups) == 1
    host.groups_panel._delete_groups([gid])

    def fail_export(*args, **kwargs):
        raise PermissionError("registration not writable")

    with monkeypatch.context() as failure:
        failure.setattr(scans_panel, "export_markers", fail_export)
        with pytest.raises(UserError, match="Sticker export still pending"):
            host.scans_panel.ms_save_all_scans()

    assert not host.groups and not host.scans_panel.ms_dirty()
    assert load_group_doc(host.project_dir, gid) is None
    assert any(o.marker == "SAVED_MARK" for o in load_markers(win.project_root).observations)
    assert host.save_all_btn.isEnabled()
    host.save_all_btn.click()
    win.set_workspace("register")
    assert win.workspace == "register"
    _assert_deleted_sticker_is_out_of_register(win)


def test_window_close_saves_groups_and_exports_stickers(mark_window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.project import load_group_doc
    from cloudet.registration.markers import load_markers

    win = mark_window
    host = win.mark_host
    gid = _saved_sticker(win)
    host.groups_panel._delete_circles([(gid, 0)])
    decisions = iter((QMessageBox.Cancel, QMessageBox.Save))
    monkeypatch.setattr(win, "run_dialog", lambda box: next(decisions))
    assert not win.close()
    assert not win.closed
    assert win.close()
    assert win.closed and not host.scans_panel.ms_dirty()
    assert not load_group_doc(host.project_dir, gid)["fit"].get("circles")
    assert not any(o.marker == "SAVED_MARK" for o in load_markers(win.project_root).observations)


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


def test_mark_host_covers_calls_to_other_panels_in_the_legacy_sources(mark_window):
    import ast
    from pathlib import Path

    from cloudet.ui import main_window

    host = mark_window.mark_host
    stubs = ("reduction_panel", "measure_panel", "review_panel", "faces_panel", "registration_panel",
             "across_scans_panel", "register_browser_panel", "residuals_panel")
    panels = ("groups_panel", "settings_panel", "render_panel", "frame_panel", "uv_panel", "feature_panel",
              "scans_panel", "workspace_panel", "app_common", "edit_state")
    ui = Path(main_window.__file__).parent
    missing = []
    for module in panels:
        source = ast.parse((ui / f"{module}.py").read_text(encoding="utf-8"))
        for node in ast.walk(source):
            if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Attribute):
                continue
            panel = node.value
            if panel.attr in stubs and not callable(getattr(getattr(host, panel.attr), node.attr, None)):
                missing.append(f"{module}.py:{node.lineno}: {panel.attr}.{node.attr}")
    assert not missing, "The old Mark panels call methods missing on the host:\n" + "\n".join(missing)


def test_legacy_and_embedded_mark_share_controls_shortcuts_and_3d_setup(mark_window, qapp, tmp_path):
    from PySide6.QtGui import QShortcut
    from PySide6.QtWidgets import QLabel, QPushButton, QTabWidget

    from cloudet.ui.main_window import CloudetAppWindow
    from cloudet.ui.scans_panel import MultiScanPanel

    old = CloudetAppWindow(_photo_project(tmp_path / "old"))
    old.show()
    qapp.processEvents()
    win = mark_window
    new = win.mark_host
    try:
        for panel in ("groups_panel", "settings_panel", "render_panel", "frame_panel", "uv_panel", "feature_panel"):
            assert isinstance(getattr(new, panel), type(getattr(old, panel)))
        assert isinstance(new.scans_panel, MultiScanPanel)
        assert (new.browser_dock.windowTitle(), new.uv_dock.windowTitle()) == (
            old.browser_dock.windowTitle(), old.uv_dock.windowTitle(),
        )

        def buttons(dock, *, visible_only):
            return sorted(b.text() for b in dock.findChildren(QPushButton)
                          if b.text() and (not visible_only or b.isVisibleTo(dock)))

        for attr in ("browser_dock", "uv_dock", "markers_dock"):
            visible_only = attr == "browser_dock"  # the old Browser also contains its other workspaces
            legacy = buttons(getattr(old, attr), visible_only=visible_only)
            if attr == "uv_dock":
                for label in ("Apply display", "Refit selection", "Clear selection", "Clear refit"):
                    legacy.remove(label)
                legacy.extend(("Fit plane in region", "Clear region", "Undo plane in region", "Fit marker in region"))
                legacy.sort()
            actual = buttons(getattr(new, attr), visible_only=visible_only)
            if attr == "uv_dock" and "Apply display" in actual:
                assert new.uv_panel.uv_apply_display_btn.isHidden()  # pending Qt deletion
                actual.remove("Apply display")
            assert actual == legacy
        for host in (old, new):
            tabs = host.browser_dock.findChild(QTabWidget)
            assert [tabs.tabText(i) for i in range(tabs.count())] == ["Groups", "Settings"]
            assert host.workspace_panel.ws_add_btn.text() == "Add scans"
            assert host.plotter.renderer.axes_widget.GetEnabled()
        assert old.plotter.actors["frame_overlay"].GetInput() == "frame: survey"
        assert "frame_overlay" not in new.plotter.actors
        assert any(actor.GetText(2) == "P : Pick" for actor in old.plotter.actors.values()
                   if hasattr(actor, "GetText"))
        assert any(label.text() == "P : Pick" for label in new.centralWidget().findChildren(QLabel))

        # Compare Qt keys belonging to Mark. The old window also owns the
        # hidden Measure shortcut and the Esc shortcut for its reduction tree.
        def keys(frame, host):
            parents = (frame, host.uv_dock, host.rd_tree)
            return sorted((s.key().toString(), s.context().value) for s in frame.findChildren(QShortcut)
                          if s.parent() in parents and not (s.parent() is host.rd_tree and s.key().toString() == "Esc"))

        assert keys(win, new) == keys(old, old)
        assert set(new.plotter.iren._key_press_event_callbacks) == set(old.plotter.iren._key_press_event_callbacks)
        actions = [a.text() for a in new.project_menu.actions() if not a.isSeparator()]
        assert actions == ["Add scans (PLY files)…", "Add scans (all PLY files in a folder)…",
                           "Import single-scan project into a scan…"]
        assert new.scans_panel.ms_add_files_act.isVisible() and new.scans_panel.ms_add_folder_act.isVisible()
    finally:
        old.close()
        qapp.processEvents()


def test_mark_buttons_are_blue_only_when_they_write_a_file(mark_window, monkeypatch):
    from PySide6.QtWidgets import QPushButton

    from cloudet.ui.markers_dialog import ManualMarkersDialog

    host = mark_window.mark_host
    blue = sorted(b.text() for b in host.findChildren(QPushButton) if b.objectName() == "primaryBtn")
    assert blue == sorted(["Save All", "Export markers…", "Save as Default"])
    assert (host.fit_btn.objectName(), host.apply_btn.objectName()) == ("secondaryBtn", "secondaryBtn")
    # other roles keep their own look: the red Delete and the depth candidate arrows
    assert host.delete_btn.objectName() == "dangerBtn"
    arrows = host.groups_panel.depth_prev_btn, host.groups_panel.depth_next_btn
    assert [b.objectName() for b in arrows] == ["depthArrow", "depthArrow"]
    assert host.uv_panel.uv_fit_circle_btn.isCheckable()  # its blue is the waiting state, kept

    dlg = ManualMarkersDialog(host, [], [], lambda observations: True)
    monkeypatch.setattr(dlg, "exec", lambda: 0)
    host.scans_panel._markers_run_dialog(dlg)
    assert not [b.text() for b in dlg.findChildren(QPushButton) if b.objectName() == "primaryBtn"]
