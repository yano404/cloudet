from __future__ import annotations

from cloudet.gui.common.jobs import JobName
import pytest
from tests.support.photo_testbed import make_photo_window, qapp, mark_window
from tests.support.mark_export_testbed import close_without_retry, save_sticker, mark_export_window


pytestmark = pytest.mark.rendering


@pytest.mark.parametrize("retry_from", ["workspace", "save_all"])
def test_failed_export_stays_pending(mark_window, monkeypatch, retry_from):
    """Failed sticker export remains pending."""
    from PySide6.QtWidgets import QMessageBox

    from tests.support.project_records import load_plane_doc
    from cloudet.data.markers import load_markers
    from cloudet.mark import sticker_export

    window = mark_window
    host = window.mark_page
    recording = host.sticker_recording
    gid = save_sticker(window)
    host.browser.plane_tree.edits.delete_circles([(gid, 0)])
    export = sticker_export.export_markers
    prompts = []

    def fail_once(*args, **kwargs):
        monkeypatch.setattr(sticker_export, "export_markers", export)
        raise PermissionError("registration not writable")

    def save(box):
        prompts.append(box.text())
        return QMessageBox.Save

    monkeypatch.setattr(sticker_export, "export_markers", fail_once)
    monkeypatch.setattr(window.dialogs, "run", save)
    window.actions.raise_errors = False
    window.toolbar.commands["register"].trigger()
    assert window.workspace == "mark" and recording.export_pending and not host.scans.has_dirty_planes()
    assert "Sticker export still pending" in window.actions.errors[-1]
    assert not load_plane_doc(host.state.project_dir, gid)["fit"].get("circles")
    assert any(o.marker == "SAVED_MARK" for o in load_markers(window.project_state.view.root).observations)
    for box in window.findChildren(QMessageBox):
        box.close()

    if retry_from == "save_all":
        host.browser.save_all_btn.click()
    window.toolbar.commands["register"].trigger()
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


def test_unreadable_scan_stays_pending(mark_export_window, monkeypatch):
    """Unreadable group keeps its scan pending until repaired."""
    from PySide6.QtWidgets import QMessageBox

    from tests.support.project_records import load_plane_doc
    from cloudet.data.markers import load_markers

    window = mark_export_window
    host = window.mark_page
    gid = save_sticker(window)
    broken_id = host.window().project_state.mark.add_plane([3, 4, 5], name="unreadable group", fit={"plane": None})
    host.stickers.save_all_scans()
    broken_indices = host.state.project_dir / "planes" / load_plane_doc(host.state.project_dir, broken_id)["indices_file"]
    original = broken_indices.read_bytes()
    damaged = b"not a NumPy indices file"
    broken_indices.write_bytes(damaged)
    # PlaneRegion loading schedules its own modal integrity warning for the next Qt event.
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: QMessageBox.Ok)
    host.window().project_state.mark.discard("scan_1")
    assert broken_id in host.window().project_state.mark.doc("scan_1").unreadable
    host.browser.plane_tree.edits.delete_circles([(gid, 0)])
    monkeypatch.setattr(window.dialogs, "run", lambda _dialog: QMessageBox.Save)

    window.actions.raise_errors = False
    window.toolbar.commands["register"].trigger()
    assert window.workspace == "mark"
    assert not load_plane_doc(host.state.project_dir, gid)["fit"].get("circles")
    assert broken_indices.read_bytes() == damaged
    assert any(o.marker == "SAVED_MARK" for o in load_markers(window.project_state.view.root).observations)

    for box in window.findChildren(QMessageBox):
        box.close()

    broken_indices.write_bytes(original)
    host.window().project_state.mark.discard("scan_1")
    assert not host.window().project_state.mark.doc("scan_1").unreadable
    window.actions.raise_errors = True
    assert host.browser.save_all_btn.isEnabled()
    host.browser.save_all_btn.click()
    window.toolbar.commands["register"].trigger()
    assert window.workspace == "register"
    assert_sticker_removed(window)


def test_register_refuses_pending_export(mark_export_window, monkeypatch):
    """Register refuses pending stickers after reopening."""
    from PySide6.QtWidgets import QMessageBox

    from cloudet.gui.common.job_queue import JobQueue
    from cloudet.gui.window import ProjectWindow
    from tests.support.project_records import load_plane_doc
    from cloudet.data.markers import load_markers
    from cloudet.mark import sticker_export
    from cloudet.gui.common.errors import UserError

    window = mark_export_window
    host = window.mark_page
    gid = save_sticker(window)
    host.browser.plane_tree.edits.delete_circles([(gid, 0)])

    def fail_export(*args, **kwargs):
        raise PermissionError("registration not writable")

    with monkeypatch.context() as failure:
        failure.setattr(sticker_export, "export_markers", fail_export)
        with pytest.raises(UserError, match="Sticker export still pending"):
            host.stickers.save_all_scans()
        assert not load_plane_doc(host.state.project_dir, gid)["fit"].get("circles")
        assert any(o.marker == "SAVED_MARK" for o in load_markers(window.project_state.view.root).observations)
        close_without_retry(window)

    started = []
    monkeypatch.setattr(JobQueue, "submit", lambda _queue, name, _fn, _done, **_inputs: started.append(name))
    reopened = ProjectWindow(window.project_state.view.root)
    monkeypatch.setattr(reopened.dialogs, "run", lambda dialog: pytest.fail(f"unexpected dialog: {dialog.text()}"))
    try:
        assert reopened.workspace == "register"
        reopened.guard(reopened.register_panes.precheck.run)
        reopened.guard(reopened.registration.adjust)
        assert not {JobName.PRECHECK, JobName.ADJUST}.intersection(started)
        messages = " ".join([*reopened.actions.errors, reopened.statusBar().currentMessage()]).lower()
        assert "sticker" in messages and "export" in messages
        for box in reopened.findChildren(QMessageBox):
            box.close()

        reopened.set_workspace("mark")
        reopened.actions.raise_errors = True
        assert reopened.mark_page.browser.save_all_btn.isEnabled()
        reopened.mark_page.browser.save_all_btn.click()
        reopened.set_workspace("register")
        assert reopened.workspace == "register"
        assert_sticker_removed(reopened)

        reopened.register_panes.precheck.run()
        assert JobName.PRECHECK in started
    finally:
        close_without_retry(reopened)


def test_save_all_retries_after_last_delete(mark_export_window, monkeypatch):
    """Save all retries sticker export after the last group is deleted."""
    from tests.support.project_records import load_plane_doc
    from cloudet.data.markers import load_markers
    from cloudet.mark import sticker_export
    from cloudet.gui.common.errors import UserError

    window = mark_export_window
    host = window.mark_page
    gid = save_sticker(window)
    assert len(host.edits.planes) == 1
    host.browser.plane_tree.edits.delete_planes([gid])

    def fail_export(*args, **kwargs):
        raise PermissionError("registration not writable")

    with monkeypatch.context() as failure:
        failure.setattr(sticker_export, "export_markers", fail_export)
        with pytest.raises(UserError, match="Sticker export still pending"):
            host.stickers.save_all_scans()

    assert not host.edits.planes and not host.scans.has_dirty_planes()
    assert load_plane_doc(host.state.project_dir, gid) is None
    assert any(o.marker == "SAVED_MARK" for o in load_markers(window.project_state.view.root).observations)
    assert host.browser.save_all_btn.isEnabled()
    host.browser.save_all_btn.click()
    window.set_workspace("register")
    assert window.workspace == "register"
    assert_sticker_removed(window)


@pytest.fixture
def closing_with_a_deleted_sticker(mark_window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    window = mark_window
    page = window.mark_page
    plane_id = save_sticker(window)
    page.browser.plane_tree.edits.delete_circles([(plane_id, 0)])
    decisions = iter((QMessageBox.Cancel, QMessageBox.Save))
    monkeypatch.setattr(window.dialogs, "run", lambda box: next(decisions))
    return window, plane_id


def test_cancel_keeps_the_window_open(closing_with_a_deleted_sticker):
    window, _ = closing_with_a_deleted_sticker
    assert not window.close()
    assert not window.closed


@pytest.fixture
def closed_after_saving(closing_with_a_deleted_sticker):
    window, plane_id = closing_with_a_deleted_sticker
    window.close()
    assert window.close()
    assert window.closed
    return window, plane_id


def test_close_save_keeps_edit(closed_after_saving):
    """Save on close records the group edit."""
    from tests.support.project_records import load_plane_doc

    window, plane_id = closed_after_saving
    page = window.mark_page
    assert not page.scans.has_dirty_planes()
    assert not load_plane_doc(page.state.project_dir, plane_id)["fit"].get("circles")


def test_close_save_republishes_observations(closed_after_saving):
    """Save on close exports the updated observations."""
    from cloudet.data.markers import load_markers

    window, _ = closed_after_saving
    markers = load_markers(window.project_state.view.root)
    assert not any(observation.marker == "SAVED_MARK" for observation in markers.observations)
