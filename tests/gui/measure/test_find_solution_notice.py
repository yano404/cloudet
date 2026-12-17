"""Retire a completed solution change notice when Find adopts a new measurement."""

from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.data.face_acquisition import cached_face_acquisition_path, confirmed_acquisition_path, load_face_acquisition
from cloudet.data.files import FileVersion, track_publications
from cloudet.data.formats import TRANSFORMS, load_payload, store_payload
from cloudet.data.operations.find_history import find_result_key
from cloudet.data.operations.operation_history import FIND_ACTION, is_acquisition_input, read_operation_history
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.data.solutions import record_solution, save_solution
from cloudet.data.survey.paths import result_path
from cloudet.gui.common import render_surface
from cloudet.gui.measure import face_details, face_search
from cloudet.gui.project_state import SolutionNotice
from cloudet.measure.find_faces import find_faces
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import refit_stale_survey, run_survey
from tests.support.register_testbed import open_window
from tests.support.survey_testbed import photogrammetry_search_project


def test_find_clears_only_a_completed_switch_notice_after_adoption(tmp_path, qtbot, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("3D unavailable")

    monkeypatch.setattr(render_surface, "create_render_view", unavailable)
    photogrammetry_search_project(tmp_path)
    registration = load_payload(transforms_path(tmp_path), TRANSFORMS)
    registration["adjustment_id"] = "revised"
    registration["transforms"]["second"][0][3] = 1.
    kept = transforms_path(tmp_path, "s0001")
    store_payload(kept, TRANSFORMS, registration, root=tmp_path)
    np.savez(covariance_path(tmp_path, "s0001"), covariance=np.zeros((0, 0)), origin=np.zeros(3),
             scan_ids=np.array([], dtype=str), scan_columns=np.array([], dtype=int), adjustment_id="revised")
    save_solution(tmp_path, record_solution("s0001", {}, adjustment_id="revised", transforms=kept.name))
    find_faces(tmp_path, cancelled=lambda: False, progress=lambda *_: None)
    run_survey(tmp_path)

    runs = []
    refits = []
    refit_stale = face_details.refit_stale_survey
    measuring, release = Event(), Event()

    def measure(*args, **kwargs):
        runs.append(None)
        if len(runs) == 1:
            measuring.set()
            assert release.wait(15)
            assert kwargs["cancelled"]()
        elif len(runs) == 2:
            raise OSError("Cannot measure the found faces")
        runs[-1] = run_survey(*args, **kwargs)
        return runs[-1]

    monkeypatch.setattr(face_search, "run_survey", measure)

    def stale_refit(*args, **kwargs):
        refits.append(args)
        return refit_stale(*args, **kwargs)

    monkeypatch.setattr(face_details, "refit_stale_survey", stale_refit)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page

        def record_for(identity):
            record = page.faces.record
            return record is not None and record.solution.identity == identity and record.is_current

        qtbot.waitUntil(lambda: record_for("placed"), timeout=15_000)
        window.set_workspace("register")
        solutions = window.register_panes.solutions_tab
        window.register_panes.tabs.setCurrentWidget(solutions.page)
        solutions.radios["s0001"].click()
        qtbot.waitUntil(lambda: not window.job_queue.sequence.busy, timeout=15_000)
        window.set_workspace("measure")
        qtbot.waitUntil(lambda: record_for("revised"), timeout=30_000)
        notice = window.project_state.view.measure_solution_notice
        assert not notice.can_retry and "Measured 1 faces" in notice.message
        assert page.solution_notice.text().endswith(notice.message)
        measured = result_path(tmp_path, "revised")
        status_events = []
        show_status = window.status

        def remember_status(message, *args, **kwargs):
            status_events.append(message)
            show_status(message, *args, **kwargs)

        monkeypatch.setattr(window, "status", remember_status)

        def find_finished(count):
            return len(runs) == count and not page.face_search.running and record_for("revised")

        qtbot.waitUntil(page.stages.find.isEnabled, timeout=15_000)
        before_stop = measured.read_bytes(), FileVersion.at_path(measured)
        before_stop_history = read_operation_history(tmp_path)
        before_stop_find = load_face_acquisition(tmp_path, "revised").result_key
        before_stop_undo = window.edit_history.stack.index()
        before_stop_refits = tuple(refits)
        try:
            page.stages.find.click()
            qtbot.waitUntil(measuring.is_set, timeout=30_000)
            assert window.project_state.view.measure_solution_notice == notice
            page.stages.cancel.click()
        finally:
            release.set()
        qtbot.waitUntil(lambda: not page.face_search.running and page.faces.record_reads.worker is None
                        and not window.job_queue.sequence.busy and page.faces.record is not None, timeout=30_000)
        assert window.project_state.view.measure_solution_notice == notice
        assert runs == [None] and not page.faces.record.is_current
        assert load_active_survey(tmp_path).body == page.faces.record.body
        assert (measured.read_bytes(), FileVersion.at_path(measured)) == before_stop
        assert tuple(refits) == before_stop_refits
        assert_just_published_find(tmp_path, before_stop_history, "revised", prior_acquisition=before_stop_find)
        assert window.edit_history.stack.index() == before_stop_undo + 1
        assert not any("could not finish" in event or "Could not find faces" in event or "Recalculating" in event
                       for event in status_events)

        history = read_operation_history(tmp_path)
        undo_index = window.edit_history.stack.index()
        status_events.clear()
        qtbot.waitUntil(page.stages.find.isEnabled, timeout=15_000)
        page.stages.find.click()
        qtbot.waitUntil(lambda: find_finished(2), timeout=30_000)
        assert window.project_state.view.measure_solution_notice == notice
        assert runs[1] is None and load_active_survey(tmp_path).body == page.faces.record.body
        assert "Find results saved. Measure could not finish: Cannot measure the found faces" in status_events
        assert_just_published_find(tmp_path, history, "revised")
        assert window.edit_history.stack.index() == undo_index + 1
        prior_refits = tuple(refits)
        assert len(prior_refits) == len(before_stop_refits) + 1

        qtbot.waitUntil(page.stages.find.isEnabled, timeout=15_000)
        page.stages.find.click()
        qtbot.waitUntil(lambda: find_finished(3), timeout=30_000)
        assert runs[2].saved == measured
        assert runs[2].measurement.solution.identity == "revised"
        disk = load_active_survey(tmp_path)
        assert disk.is_current and disk.body == page.faces.record.body
        assert disk.face("top").plane is not None
        assert tuple(refits) == prior_refits
        assert window.project_state.view.measure_solution_notice is None
        assert not page.solution_notice.text()


def test_reentering_measure_keeps_the_new_read_after_find_stop(tmp_path, qtbot, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("3D unavailable")

    monkeypatch.setattr(render_surface, "create_render_view", unavailable)
    photogrammetry_search_project(tmp_path)
    before_find = find_faces(tmp_path, cancelled=lambda: False, progress=lambda *_: None, compute_backend="numpy")
    run_survey(tmp_path)
    previous = read_operation_history(tmp_path)
    fit = result_path(tmp_path, "placed")
    before = fit.read_bytes(), FileVersion.at_path(fit)
    at_measure, release, stopped, deliver = Event(), Event(), Event(), Event()
    writes, refits = [], []

    def measure_with_stop(root, *, cancelled, progress):
        def before_fit(done, total):
            progress(done, total)
            if not done:
                at_measure.set()
                assert release.wait(15) and cancelled()

        with track_publications(lambda _source, target: writes.append(("explicit", target))):
            result = run_survey(root, cancelled=cancelled, progress=before_fit)
        assert result is None and (fit.read_bytes(), FileVersion.at_path(fit)) == before
        stopped.set()
        assert deliver.wait(15)
        return result

    def measure_after_reentry(root, adjustment):
        refits.append(adjustment)
        with track_publications(lambda _source, target: writes.append(("automatic", target))):
            return refit_stale_survey(root, adjustment)

    monkeypatch.setattr(face_search, "run_survey", measure_with_stop)
    monkeypatch.setattr(face_details, "refit_stale_survey", measure_after_reentry)
    with open_window(qtbot, tmp_path) as window:
        monkeypatch.setattr(window.preferences, "compute_backend", "auto")
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(lambda: page.faces.record is not None and page.faces.record.is_current
                       and page.stages.find.isEnabled(), timeout=30_000)
        try:
            page.stages.find.click()
            qtbot.waitUntil(at_measure.is_set, timeout=30_000)
            page.stages.cancel.click()
            release.set()
            qtbot.waitUntil(stopped.is_set, timeout=15_000)
            assert page.face_search.running and not any(target == fit for _, target in writes)
            assert_just_published_find(tmp_path, previous, "placed")
            assert load_face_acquisition(tmp_path, "placed").result_key != before_find.result_key

            window.set_workspace("register")
            assert window.workspace == "register"
            window.set_workspace("measure")
            assert window.workspace == "measure"
            reading = page.faces.pending_result_read
            assert reading is not None and reading.selection[4]
        finally:
            release.set()
            deliver.set()

        qtbot.waitUntil(lambda: not page.face_search.running and page.faces.record_reads.worker is None
                       and not window.job_queue.sequence.busy and page.faces.record is not None, timeout=30_000)
        assert refits == ["placed"] and [phase for phase, target in writes if target == fit] == ["automatic"]
        assert FileVersion.at_path(fit) != before[1] and fit.read_bytes() != before[0]
        assert page.faces.record.is_current and load_active_survey(tmp_path).is_current
        assert window.edit_history.stack.count() == window.edit_history.stack.index() == 1


def assert_just_published_find(root, previous, solution, *, prior_acquisition=None):
    operations = read_operation_history(root).operations
    original_size = len(previous.operations)
    assert operations[:original_size] == previous.operations
    appended = operations[original_size:]
    action = appended[-1]
    assert action.kind == FIND_ACTION
    if prior_acquisition is None:
        assert appended == (action,)
    else:
        starting, _ = appended
        assert is_acquisition_input(starting) and starting.targets == (action.identity,)
        assert starting.values["acquisitions"] == {solution: prior_acquisition}
    saved = load_face_acquisition(root, solution)
    assert saved.result_key == find_result_key(action) and saved.faces["top"].sources
    assert cached_face_acquisition_path(root, solution, saved.result_key).is_file()
    assert confirmed_acquisition_path(root, solution, saved.result_key).is_file()


def test_find_failure_before_publication_reports_search_error(tmp_path, qtbot, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("3D unavailable")

    def refuse_find(*args, **kwargs):
        raise OSError("No search inputs")

    def unexpected_measure(*args, **kwargs):
        pytest.fail("A failed search reached Measure")

    monkeypatch.setattr(render_surface, "create_render_view", unavailable)
    photogrammetry_search_project(tmp_path)
    monkeypatch.setattr(face_search, "find_faces", refuse_find)
    monkeypatch.setattr(face_search, "run_survey", unexpected_measure)

    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(page.stages.find.isEnabled, timeout=15_000)
        page.stages.find.click()
        qtbot.waitUntil(lambda: not page.face_search.running
                        and window.status_message(workspace="measure") == "Could not find faces: No search inputs",
                        timeout=15_000)
        assert read_operation_history(tmp_path) is None and load_face_acquisition(tmp_path, "placed") is None
        assert window.edit_history.stack.count() == 0


def test_cancel_does_not_hide_a_measure_error_after_find(monkeypatch):
    stopped = Event()
    cause = OSError("Measuring failed while stopping")

    def fail_measure(*args, **kwargs):
        stopped.set()
        raise cause

    monkeypatch.setattr(face_search, "find_faces", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(face_search, "run_survey", fail_measure)
    window = SimpleNamespace(
        preferences=SimpleNamespace(compute_backend="numpy"),
        edit_history=SimpleNamespace(run_job=lambda _root, calculate, job: calculate(job)),
    )
    signal = SimpleNamespace(emit=lambda *_: None)
    view = SimpleNamespace(window=window, found=signal, fitting=signal)
    work = face_search.FaceSearch._search(view, SimpleNamespace(selection=(None,)))
    job = SimpleNamespace(cancelled=stopped.is_set, report_progress=lambda *_: None)

    with pytest.raises(RuntimeError, match=str(cause)) as failure:
        work(job)

    assert stopped.is_set() and failure.value.__cause__ is cause


@pytest.mark.parametrize("read", ["before stop", "after stop", "invalidated"])
def test_stopped_find_only_defers_to_a_new_pending_read(read):
    earlier, later = object(), object()
    attempt = face_search._FindRequest(stopped=True, measure_read_at_stop=earlier)
    request = SimpleNamespace(selection=(None, attempt, ()))
    reloads, refreshed = [], []
    details = face_details.FaceDetails.__new__(face_details.FaceDetails)
    details._record_request = earlier if read == "before stop" else later
    details.record_reads = SimpleNamespace(accepts=lambda current: read != "invalidated")
    details.reload = lambda **options: reloads.append(options)
    state = SimpleNamespace(accepts=lambda inputs: inputs is request)
    page = SimpleNamespace(faces=details,
                           timeline=SimpleNamespace(refresh_timeline=lambda: refreshed.append("timeline")),
                           update_face_stage=lambda: refreshed.append("stage"))
    search = SimpleNamespace(_measured_solution=None, work=SimpleNamespace(wanted=None),
                             window=SimpleNamespace(workspace="measure", project_state=state),
                             page=page, refresh=lambda: refreshed.append("guides"))

    face_search.FaceSearch._finished(search, request)

    stopped_reload = {"after_find": True, "measured_solution": None, "refit_if_stale": False}
    assert reloads == ([] if read == "after stop" else [stopped_reload])
    assert refreshed == ["guides", "timeline", "stage"]


@pytest.mark.parametrize("protected", ["retry", "newer notice", "other solution", "stale"])
def test_find_adoption_preserves_other_solution_notices(protected):
    notice = SolutionNotice("Earlier solution change", can_retry=protected == "retry")
    view = SimpleNamespace(root=None, adjustment_id="active", input_revision=(), measure_solution_notice=notice)
    details = face_details.FaceDetails.__new__(face_details.FaceDetails)
    details.project = SimpleNamespace(view=view, request=lambda purpose, selection, versions:
                                      SimpleNamespace(selection=selection))
    requests, notices = [], []
    details.record_reads = SimpleNamespace(request=requests.append)
    details.prepare_reload = lambda: None
    details._switch_from = None
    details.show_record = lambda record, **kwargs: None
    details._refit_current_inputs = lambda root, identity: None
    details._note_solution_change = notices.append
    details.window = SimpleNamespace(files=SimpleNamespace(read_only=False), status=lambda *args, **kwargs: None)

    details.reload(after_find=True, measured_solution="other" if protected == "other solution" else "active")
    if protected == "newer notice":
        view.measure_solution_notice = SolutionNotice("New solution change")
    record = SimpleNamespace(solution=SimpleNamespace(identity="active"), is_current=protected != "stale")
    state = SimpleNamespace(refit_block=None, record=record)
    request, = requests
    details._record_done(request, SimpleNamespace(error=None, result=state))

    assert not notices
