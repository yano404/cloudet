"""Exercise close requests and saved records without running a 3D renderer."""

from contextlib import contextmanager
from dataclasses import replace
from threading import Event

import pytest
from PySide6.QtWidgets import QMessageBox

from cloudet.data.files import track_publications
from cloudet.data.mark_planes.files import scan_plane_files
from cloudet.data.presence import ProjectPresence
from cloudet.data.survey.paths import result_path
from cloudet.gui.common import render_surface
from cloudet.gui.common.jobs import Job
from cloudet.gui.common.work_sequence import CancellableStep
from cloudet.gui.measure import face_details
from cloudet.gui.window import ProjectWindow
from cloudet.measure import survey_workflow
from cloudet.measure.measure_records import load_active_survey
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.survey_testbed import picked_project
from tests.support.window_actions import wait_for_result


@pytest.fixture
def window(tmp_path, qtbot, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("3D unavailable")

    monkeypatch.setattr(render_surface, "create_render_view", unavailable)
    picked_project(tmp_path)
    survey_workflow.run_survey(tmp_path)
    view = ProjectWindow(tmp_path)
    view.show()
    try:
        yield view
    finally:
        if not view.closed:
            wait_for_result(qtbot, lambda: not view.job_queue.sequence.busy)
            if view.mark_page is not None:
                view.project_state.mark.discard_all()
            monkeypatch.setattr(view.dialogs, "run", lambda _dialog: QMessageBox.Discard)
            assert view.close()


@contextmanager
def _before_refit_publication(window, root, qtbot, monkeypatch, *, fail=False):
    record = load_active_survey(root)
    destination = result_path(root, record.solution.identity)
    edit_objects(root, "assume face error", "front", 0.05)
    assert not load_active_survey(root).is_current
    entered, release = Event(), Event()

    def before_replace(staged, path):
        if path == destination and not entered.is_set():
            assert staged.is_file()
            entered.set()
            assert release.wait(10)
            if fail:
                raise OSError("measurement publication refused")

    publish = survey_workflow.save_measure_results

    def controlled_save(*args, **kwargs):
        with track_publications(before_replace):
            return publish(*args, **kwargs)

    with monkeypatch.context() as control:
        control.setattr(survey_workflow, "save_measure_results", controlled_save)
        try:
            window.set_workspace("measure")
            wait_for_result(qtbot, entered.is_set)
            yield destination, release
        finally:
            release.set()
            wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)


def _open_mark(window, qtbot):
    window.set_workspace("mark")
    page = window.mark_page
    wait_for_result(qtbot, lambda: page.state.open_scan == "scan" and len(page.state.full_points))
    window.set_workspace("register")
    return page


def _can_edit(root):
    presence = ProjectPresence()
    try:
        presence.open(root, lambda _warning: None)
        return not presence.read_only
    finally:
        presence.close()


@pytest.mark.parametrize("opens_mark", [False, True], ids=["no Mark", "Mark opened"])
@pytest.mark.parametrize("fail", [False, True], ids=["published", "refused"])
def test_close_waits_for_successful_refit(window, tmp_path, qtbot, monkeypatch, opens_mark, fail):
    if opens_mark:
        _open_mark(window, qtbot)
    with _before_refit_publication(window, tmp_path, qtbot, monkeypatch, fail=fail) as (destination, release):
        previous = destination.read_bytes()
        assert not window.close()
        assert not window.closed and not _can_edit(tmp_path)
        release.set()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
        if fail:
            assert not window.closed and not _can_edit(tmp_path)
            assert "Measure could not recalculate" in window.status_message(workspace="measure")
        else:
            assert window.closed and _can_edit(tmp_path)
        assert (destination.read_bytes() == previous) == fail
        assert load_active_survey(tmp_path).is_current == (not fail)


def test_close_request_does_not_run_after_a_blocked_refit_with_a_current_result(window, tmp_path, qtbot, monkeypatch):
    refit = face_details.refit_stale_survey
    reason = "Saved Find results could not be read."

    def blocked_refit(*args):
        state = refit(*args)
        assert state.record is not None and state.record.is_current
        return replace(state, refit_block=reason)

    monkeypatch.setattr(face_details, "refit_stale_survey", blocked_refit)
    with _before_refit_publication(window, tmp_path, qtbot, monkeypatch) as (_destination, release):
        assert not window.close()
        release.set()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
        assert not window.closed and not _can_edit(tmp_path)
        assert window.status_message(workspace="measure") == reason


def test_close_request_does_not_interrupt_following_work(window, tmp_path, qtbot, monkeypatch):
    started, finish = Event(), Event()
    sequence = window.job_queue.sequence

    def calculate():
        started.set()
        assert finish.wait(10)

    def following_steps():
        yield calculate

    def start_following():
        sequence.finished.disconnect(start_following)
        window.run_steps("Probe following work", following_steps(), workspace="measure")

    with _before_refit_publication(window, tmp_path, qtbot, monkeypatch) as (_destination, release):
        sequence.finished.connect(start_following)
        try:
            assert not window.close()
            release.set()
            wait_for_result(qtbot, started.is_set)
            assert not window.closed and not _can_edit(tmp_path)
        finally:
            finish.set()
        wait_for_result(qtbot, lambda: not sequence.busy)
        assert not window.closed and not _can_edit(tmp_path)


@pytest.mark.parametrize("choice", ["cancel", "save refuses", "save"])
def test_duplicate_close_requests_prompt_once_for_unsaved_mark(window, tmp_path, qtbot, monkeypatch, choice):
    page = _open_mark(window, qtbot)
    plane = window.project_state.mark.add_plane([0, 1, 2])
    folder = page.state.project_dir
    prompts = []

    def ask(dialog):
        prompts.append(dialog.text())
        return QMessageBox.Cancel if choice == "cancel" else QMessageBox.Save

    def refuse_save():
        raise OSError("Mark save refused")

    monkeypatch.setattr(window.dialogs, "run", ask)
    if choice == "save refuses":
        monkeypatch.setattr(page.stickers, "save_all_scans", refuse_save)
        monkeypatch.setattr(window.actions, "show_error", lambda _error: None)
    with _before_refit_publication(window, tmp_path, qtbot, monkeypatch) as (_destination, release):
        assert not window.close()
        assert not window.close()
        assert not prompts
        release.set()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
        assert prompts == ["Save Mark changes before closing?"]
        saved, unreadable = scan_plane_files(folder)
        assert not unreadable
        if choice == "save":
            assert window.closed and _can_edit(tmp_path)
            assert [item.plane_id for item in saved] == [plane]
        else:
            assert not window.closed and not _can_edit(tmp_path)
            assert page.scans.has_dirty_planes() and not saved


def test_close_during_cancellable_work_keeps_the_stop_path(window, tmp_path, qtbot, monkeypatch):
    entered, stop_requested = Event(), Event()
    stop = Job.stop

    def mark_stopped(job):
        stop(job)
        stop_requested.set()

    def calculate(job):
        entered.set()
        assert stop_requested.wait(10)
        assert job.cancelled()

    def steps():
        yield CancellableStep("Probe cancellable work", calculate)

    monkeypatch.setattr(Job, "stop", mark_stopped)
    window.run_steps("Probe cancellable work", steps(), workspace="register")
    try:
        wait_for_result(qtbot, entered.is_set)
        assert not window.close()
        wait_for_result(qtbot, lambda: window.closed)
        assert _can_edit(tmp_path)
    finally:
        stop_requested.set()


def test_close_during_other_work_does_not_request_a_later_close(window, tmp_path, qtbot):
    entered, release = Event(), Event()

    def calculate():
        entered.set()
        assert release.wait(10)

    def steps():
        yield calculate

    window.run_steps("Probe other work", steps(), workspace="register")
    try:
        wait_for_result(qtbot, entered.is_set)
        assert not window.close()
    finally:
        release.set()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
    assert not window.closed and not _can_edit(tmp_path)
