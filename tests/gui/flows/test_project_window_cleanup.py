"""Release a retiring project's resources at the same boundary on every exit."""

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QDockWidget, QMessageBox

from cloudet.data.presence import ProjectPresence
from cloudet.data.scans import ScanSet, save_scans
from cloudet.gui import window as window_module
from cloudet.gui.window import ProjectWindow
from cloudet.gui.common import render_surface
from cloudet.gui.mark.page import MarkPage
from cloudet.gui.measure.page import MeasurePage
from cloudet.gui.register.summary import SummaryPanel
from cloudet.measure.survey_workflow import run_survey

from cloudet.gui.project_selection import FaceKey
from tests.support.photo_testbed import make_photo_window
from tests.support.project_records import leave_interrupted_update
from tests.support.project_menu_testbed import choose, edited_mark, windows
from tests.support.register_view_testbed import window
from tests.support.survey_testbed import picked_project

pytestmark = pytest.mark.rendering


def test_failed_window_releases_canvases(windows, tmp_path, monkeypatch):
    """Failed window construction releases each canvas."""
    first, target = (tmp_path / name for name in ("first", "target"))
    save_scans(first, ScanSet())
    save_scans(target, ScanSet())
    windows.start(first)
    original = windows.current
    original_canvas = original.view3d.plotter
    closed = []
    created = []
    create = render_surface.create_render_view

    def track_creation(*args, **kwargs):
        canvas = create(*args, **kwargs)
        created.append(canvas)
        close = canvas.close

        def track_close():
            closed.append(canvas)
            close()

        monkeypatch.setattr(canvas, "close", track_close)
        return canvas

    def refuse_summary(*_):
        raise ValueError("cannot build the registration summary")

    monkeypatch.setattr(render_surface, "create_render_view", track_creation)
    monkeypatch.setattr(SummaryPanel, "__init__", refuse_summary)
    choose(windows, target, monkeypatch, "Open Project…")

    assert windows.current is original
    assert original.view3d.plotter is original_canvas
    assert len(created) == 2
    assert closed == list(reversed(created))


def test_failed_mark_setup_preserves_edits(windows, edited_mark, tmp_path, monkeypatch):
    """Failed mark preparation preserves the original edits."""
    original, group = edited_mark
    target = tmp_path / "target"
    save_scans(target, ScanSet())
    build = MarkPage.build

    def refuse_after_build(page):
        build(page)
        raise ValueError("cannot finish preparing Mark")

    monkeypatch.setattr(original.dialogs, "run", lambda _: QMessageBox.Discard)
    monkeypatch.setattr(MarkPage, "build", refuse_after_build)
    choose(windows, target, monkeypatch, "Open Project…")

    assert windows.current is original
    assert original.mark_page.edits.get_plane(group) is not None
    assert original.mark_page.scans.has_dirty_planes()
    assert not list(target.glob(".cloudet-open-*.json"))


@pytest.fixture(params=[("mark", MarkPage, "build"), ("measure", MeasurePage, "prepare_measure_panes")])
def failed_switch(window, request, monkeypatch):
    workspace, page_type, method = request.param
    prepare = getattr(page_type, method)

    def fail(page, *args):
        prepare(page, *args)
        raise ValueError("cannot finish preparing the page")

    with monkeypatch.context() as failure:
        failure.setattr(page_type, method, fail)
        with pytest.raises(ValueError, match="cannot finish preparing"):
            window.set_workspace(workspace)
    return window, workspace


def test_failed_switch_keeps_active_page(failed_switch):
    window, _ = failed_switch

    assert window.workspace == "register"
    assert window.toolbar.commands["register"].isChecked()


def test_can_retry_after_setup_failure(failed_switch, qtbot):
    window, workspace = failed_switch
    window.set_workspace(workspace)
    expected = tuple(f"n2_dock_{name}" for name in window.dockset.names_of(workspace))

    def panes_are_unique():
        mounted = [dock.objectName() for dock in window.findChildren(QDockWidget)]
        return bool(expected) and all(mounted.count(name) == 1 for name in expected)

    qtbot.waitUntil(panes_are_unique)


def test_close_drops_deferred_mark_warning(windows, tmp_path, monkeypatch):
    """Deferred mark warning is dropped with its window."""
    save_scans(tmp_path, ScanSet())
    windows.start(tmp_path)
    retiring = windows.current
    retiring.set_workspace("mark")
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))

    retiring.mark_page._warn_unreadable(1, "A group cannot be read.")
    assert retiring.close()
    QCoreApplication.sendPostedEvents(None, QEvent.MetaCall)

    assert warnings == []


def test_return_delivers_deferred_warning(windows, tmp_path, qtbot, monkeypatch):
    """Deferred warning is delivered on return to mark."""
    save_scans(tmp_path, ScanSet())
    windows.start(tmp_path)
    window = windows.current
    window.set_workspace("mark")
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, text: warnings.append(text))

    window.mark_page._warn_unreadable(1, "A group cannot be read.")
    window.set_workspace("register")
    QCoreApplication.sendPostedEvents(None, QEvent.MetaCall)
    assert not warnings

    window.set_workspace("mark")
    qtbot.waitUntil(lambda: bool(warnings))
    assert warnings == ["A group cannot be read."]


def test_project_switch_clears_measured_rows(windows, tmp_path, qtbot, monkeypatch):
    """Measured face rows do not follow a project switch."""
    first, target = (tmp_path / name for name in ("first", "target"))
    first.mkdir()
    picked_project(first)
    run_survey(first)
    save_scans(target, ScanSet())
    windows.start(first)
    original = windows.current
    original.set_workspace("measure")
    old_measure = original.measure_page
    qtbot.waitUntil(lambda: old_measure.browser.catalogue_index(FaceKey("front")).isValid())
    old_measure.browser.choose_face("front")
    old_measure.faces.open_review()
    qtbot.waitUntil(lambda: old_measure.faces.review.legend is not None)

    choose(windows, target, monkeypatch, "Open Project…")

    measure = windows.current.measure_page
    assert not measure.browser.catalogue_index(FaceKey("front")).isValid()
    assert measure.faces.review.legend is None


def test_event_loop_exit_closes_project(windows, tmp_path, monkeypatch):
    """Return from event loop closes project."""
    save_scans(tmp_path, ScanSet())
    monkeypatch.setattr(window_module, "ProjectWindows", lambda _: windows)
    monkeypatch.setattr(QApplication, "exec", lambda _app: 0)

    assert window_module.run(str(tmp_path)) == 0

    assert windows.current.closed
    assert not list(tmp_path.glob(".cloudet-open-*.json"))


def test_read_only_reports_incomplete_update(qtbot, tmp_path, monkeypatch):
    """Explain why a read-only window cannot open interrupted project records."""
    leave_interrupted_update(tmp_path)
    presence = ProjectPresence()
    presence.open(tmp_path, lambda text: pytest.fail(text))
    monkeypatch.setattr(QMessageBox, "open", lambda _: None)
    window = ProjectWindow(tmp_path)
    try:
        assert "A project update was interrupted" in window.statusBar().currentMessage()
        assert window.project_state.view.root is None
    finally:
        window.close()
        presence.close()
        qtbot.waitUntil(lambda: window.closed)
