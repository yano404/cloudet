from __future__ import annotations

from cloudet.gui.common.jobs import JobName
import pytest
from photo_testbed import make_photo_window, qapp, mark_window
from mark_export_testbed import close_without_retry, save_sticker, mark_export_window


pytestmark = pytest.mark.rendering


@pytest.mark.parametrize("retry_from", ["workspace", "save_all"])
def test_failed_sticker_export_remains_pending(mark_window, monkeypatch, retry_from):
    from PySide6.QtWidgets import QMessageBox

    from support import load_group_doc
    from cloudet.data.markers import load_markers
    from cloudet.mark import sticker_export

    window = mark_window
    host = window.mark_page
    recording = host.sticker_recording
    gid = save_sticker(window)
    host.groups_panel.groups.delete_circles([(gid, 0)])
    export = sticker_export.export_markers
    prompts = []

    def fail_once(*args, **kwargs):
        monkeypatch.setattr(sticker_export, "export_markers", export)
        raise PermissionError("registration not writable")

    def save(box):
        prompts.append(box.text())
        return QMessageBox.Save

    monkeypatch.setattr(sticker_export, "export_markers", fail_once)
    monkeypatch.setattr(window, "run_dialog", save)
    window.raise_errors = False
    window.ws_buttons["register"].click()
    assert window.workspace == "mark" and recording.export_pending and not host.scans_panel.has_dirty_groups()
    assert "Sticker export still pending" in window.errors[-1]
    assert not load_group_doc(host.state.project_dir, gid)["fit"].get("circles")
    assert any(o.marker == "SAVED_MARK" for o in load_markers(window.project_state.view.root).observations)
    for box in window.findChildren(QMessageBox):
        box.close()

    if retry_from == "save_all":
        host.groups_panel.save_all_btn.click()
    window.ws_buttons["register"].click()
    assert window.workspace == "register" and not recording.export_pending
    assert len(prompts) == (2 if retry_from == "workspace" else 1)
    if retry_from == "workspace":
        assert prompts[-1].startswith("Sticker export is still pending")
    assert not any(o.marker == "SAVED_MARK" for o in load_markers(window.project_state.view.root).observations)


def assert_sticker_removed(window):
    from cloudet.register.adjustment_inputs import adjustment_inputs

    assert window.project_state.view.settings.registration.use_stickers
    inputs = adjustment_inputs(window.project_state.view.root, window.project_state.view.settings.registration)
    assert inputs.markers is not None
    assert all(o.marker != "SAVED_MARK" for o in inputs.markers.observations)
    assert any(o.marker == "T1" for o in inputs.markers.observations)


def test_unreadable_group_keeps_its_scan_pending_until_repaired(mark_export_window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from support import load_group_doc
    from cloudet.data.markers import load_markers

    window = mark_export_window
    host = window.mark_page
    gid = save_sticker(window)
    broken_id = host.window().project_state.mark.add_group([3, 4, 5], name="unreadable group", fit={"planes": []})
    host.stickers.save_all_scans()
    broken_indices = host.state.project_dir / "groups" / load_group_doc(host.state.project_dir, broken_id)["indices_file"]
    original = broken_indices.read_bytes()
    damaged = b"not a NumPy indices file"
    broken_indices.write_bytes(damaged)
    # Group loading schedules its own modal integrity warning for the next Qt event.
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: QMessageBox.Ok)
    host.window().project_state.mark.discard("scan_1")
    assert broken_id in host.window().project_state.mark.doc("scan_1").unreadable
    host.groups_panel.groups.delete_circles([(gid, 0)])
    monkeypatch.setattr(window, "run_dialog", lambda _dialog: QMessageBox.Save)

    window.raise_errors = False
    window.ws_buttons["register"].click()
    assert window.workspace == "mark"
    assert not load_group_doc(host.state.project_dir, gid)["fit"].get("circles")
    assert broken_indices.read_bytes() == damaged
    assert any(o.marker == "SAVED_MARK" for o in load_markers(window.project_state.view.root).observations)

    for box in window.findChildren(QMessageBox):
        box.close()

    broken_indices.write_bytes(original)
    host.window().project_state.mark.discard("scan_1")
    assert not host.window().project_state.mark.doc("scan_1").unreadable
    window.raise_errors = True
    assert host.groups_panel.save_all_btn.isEnabled()
    host.groups_panel.save_all_btn.click()
    window.ws_buttons["register"].click()
    assert window.workspace == "register"
    assert_sticker_removed(window)


def test_register_refuses_pending_stickers_after_reopening(mark_export_window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.gui.common.job_queue import JobQueue
    from cloudet.gui.window import ProjectWindow
    from support import load_group_doc
    from cloudet.data.markers import load_markers
    from cloudet.mark import sticker_export
    from cloudet.gui.common.errors import UserError

    window = mark_export_window
    host = window.mark_page
    gid = save_sticker(window)
    host.groups_panel.groups.delete_circles([(gid, 0)])

    def fail_export(*args, **kwargs):
        raise PermissionError("registration not writable")

    with monkeypatch.context() as failure:
        failure.setattr(sticker_export, "export_markers", fail_export)
        with pytest.raises(UserError, match="Sticker export still pending"):
            host.stickers.save_all_scans()
        assert not load_group_doc(host.state.project_dir, gid)["fit"].get("circles")
        assert any(o.marker == "SAVED_MARK" for o in load_markers(window.project_state.view.root).observations)
        close_without_retry(window)

    started = []
    monkeypatch.setattr(JobQueue, "submit", lambda _queue, name, _fn, _done, **_inputs: started.append(name))
    reopened = ProjectWindow(window.project_state.view.root)
    monkeypatch.setattr(reopened, "run_dialog", lambda dialog: pytest.fail(f"unexpected dialog: {dialog.text()}"))
    try:
        assert reopened.workspace == "register"
        reopened.guard(reopened.register_panes.precheck.run)
        reopened.guard(reopened.registration.adjust)
        assert not {JobName.PRECHECK, JobName.ADJUST}.intersection(started)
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
        assert_sticker_removed(reopened)

        reopened.register_panes.precheck.run()
        assert JobName.PRECHECK in started
    finally:
        close_without_retry(reopened)


def test_save_all_retries_sticker_export_after_the_last_group_is_deleted(mark_export_window, monkeypatch):
    from support import load_group_doc
    from cloudet.data.markers import load_markers
    from cloudet.mark import sticker_export
    from cloudet.gui.common.errors import UserError

    window = mark_export_window
    host = window.mark_page
    gid = save_sticker(window)
    assert len(host.edits.groups) == 1
    host.groups_panel.groups.delete_groups([gid])

    def fail_export(*args, **kwargs):
        raise PermissionError("registration not writable")

    with monkeypatch.context() as failure:
        failure.setattr(sticker_export, "export_markers", fail_export)
        with pytest.raises(UserError, match="Sticker export still pending"):
            host.stickers.save_all_scans()

    assert not host.edits.groups and not host.scans_panel.has_dirty_groups()
    assert load_group_doc(host.state.project_dir, gid) is None
    assert any(o.marker == "SAVED_MARK" for o in load_markers(window.project_state.view.root).observations)
    assert host.groups_panel.save_all_btn.isEnabled()
    host.groups_panel.save_all_btn.click()
    window.set_workspace("register")
    assert window.workspace == "register"
    assert_sticker_removed(window)


def test_window_close_saves_groups_and_exports_stickers(mark_window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from support import load_group_doc
    from cloudet.data.markers import load_markers

    window = mark_window
    host = window.mark_page
    gid = save_sticker(window)
    host.groups_panel.groups.delete_circles([(gid, 0)])
    decisions = iter((QMessageBox.Cancel, QMessageBox.Save))
    monkeypatch.setattr(window, "run_dialog", lambda box: next(decisions))
    assert not window.close()
    assert not window.closed
    assert window.close()
    assert window.closed and not host.scans_panel.has_dirty_groups()
    assert not load_group_doc(host.state.project_dir, gid)["fit"].get("circles")
    assert not any(o.marker == "SAVED_MARK" for o in load_markers(window.project_state.view.root).observations)
