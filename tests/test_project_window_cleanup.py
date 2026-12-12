"""Release a retiring project's resources at the same boundary on every exit."""

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from cloudet.data.scans import ScanSet, save_scans
from cloudet.gui import window as window_module
from cloudet.gui.common import render_surface
from cloudet.gui.mark.page import MarkPage
from cloudet.gui.register.summary import SummaryPanel
from cloudet.measure.survey_workflow import run_survey

from project_menu_testbed import choose, edited_mark, windows
from survey_testbed import picked_project

pytestmark = pytest.mark.rendering


def test_failed_window_construction_releases_each_canvas(windows, tmp_path, monkeypatch):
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


def test_failed_mark_preparation_preserves_the_original_edits(windows, edited_mark, tmp_path, monkeypatch):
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


def test_deferred_mark_warning_is_dropped_with_its_window(windows, tmp_path, monkeypatch):
    save_scans(tmp_path, ScanSet())
    windows.start(tmp_path)
    retiring = windows.current
    retiring.set_workspace("mark")
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))

    retiring.mark_page._warn_unreadable(1, "A group cannot be read.")
    assert retiring.close()
    QApplication.processEvents()

    assert warnings == []


def test_deferred_warning_is_delivered_on_return_to_mark(windows, tmp_path, qtbot, monkeypatch):
    save_scans(tmp_path, ScanSet())
    windows.start(tmp_path)
    window = windows.current
    window.set_workspace("mark")
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, text: warnings.append(text))

    window.mark_page._warn_unreadable(1, "A group cannot be read.")
    window.set_workspace("register")
    QApplication.processEvents()
    assert not warnings

    window.set_workspace("mark")
    qtbot.waitUntil(lambda: bool(warnings))
    assert warnings == ["A group cannot be read."]


def test_measured_face_rows_do_not_follow_a_project_switch(windows, tmp_path, qtbot, monkeypatch):
    first, target = (tmp_path / name for name in ("first", "target"))
    first.mkdir()
    picked_project(first)
    run_survey(first)
    save_scans(target, ScanSet())
    windows.start(first)
    original = windows.current
    original.set_workspace("measure")
    old_measure = original.measure_page
    qtbot.waitUntil(lambda: ("face", "front") in old_measure.browser.items)
    old_measure.browser.choose_face("front")
    old_measure.faces.open_review()
    qtbot.waitUntil(lambda: old_measure.faces.review.legend is not None)

    choose(windows, target, monkeypatch, "Open Project…")

    measure = windows.current.measure_page
    qtbot.waitUntil(lambda: measure.catalogue.objects.worker is None)
    assert ("face", "front") not in measure.browser.items
    assert measure.faces.review.legend is None


def test_return_from_event_loop_closes_project(windows, tmp_path, monkeypatch):
    save_scans(tmp_path, ScanSet())
    monkeypatch.setattr(window_module, "ProjectWindows", lambda _: windows)
    monkeypatch.setattr(QApplication, "exec", lambda _app: 0)

    assert window_module.run(str(tmp_path)) == 0

    assert windows.current.closed
    assert not list(tmp_path.glob(".cloudet-open-*.json"))
