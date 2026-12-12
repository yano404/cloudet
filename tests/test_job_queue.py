"""Check delivery at the shared boundary used by both workspaces."""

from threading import Event

import pytest
from PySide6.QtWidgets import QStatusBar, QWidget

from cloudet.gui.project_state import ProjectState
from cloudet.gui.common.job_queue import JobQueue
from cloudet.gui.common.jobs import JobAccess, JobName, JobOptions, JobPurpose, RequestOptions
from cloudet.gui.common.messages import WindowStatus


@pytest.fixture
def work(qtbot):
    parent = QWidget()
    qtbot.addWidget(parent)
    state = ProjectState()
    closed = Event()
    queue = JobQueue(parent, state, deliver=lambda done: done(), closed=closed.is_set, changed=lambda: None)
    yield queue, state, closed
    closed.set()
    queue.close()


def test_delivers_only_the_latest_waiting_request(work, qtbot):
    queue, _, _ = work
    started, release = Event(), Event()
    applied = []
    computed = []

    def calculate(value):
        computed.append(value)
        if value == "first":
            started.set()
            if not release.wait(10):
                raise TimeoutError("test did not release the first job")
        return value

    lane = queue.latest(JobPurpose.FACE_MAP, lambda value: lambda _: calculate(value),
                        lambda value, job: applied.append(job.result))
    lane.request("first")
    try:
        qtbot.waitUntil(started.is_set)
        lane.request("second")
        lane.request("third")
    finally:
        release.set()
    qtbot.waitUntil(lambda: lane.worker is None)
    assert computed == ["first", "third"]
    assert applied == ["third"]


def test_rechecks_the_input_version_at_delivery(work, qtbot):
    queue, state, _ = work
    applied = []
    versions = ["original"]

    with queue.editing():
        queue.submit(JobName.CHECK, lambda _: 1, applied.append, options=JobOptions(
                versions=lambda: tuple(versions),
                inputs=state.request(JobName.CHECK, versions=tuple(versions)),
            ))
        job = queue.active[JobName.CHECK]
        qtbot.waitUntil(job.isFinished)
        versions[0] = "replaced"

    qtbot.waitUntil(lambda: not queue.active)
    assert applied == []


def test_partial_updates_follow_the_same_request_version(work):
    queue, state, _ = work
    release = Event()
    lane = queue.latest(JobPurpose.REQUEST, lambda request: lambda _job: release.wait(10),
                        lambda *_: None, options=RequestOptions(current=state.accepts))
    first = state.request("faces", ("first",))
    lane.request(first)
    try:
        assert lane.accepts(first)
        second = state.request("faces", ("second",))
        lane.request(second)
        assert lane.accepts(second)
        assert not lane.accepts(first)
    finally:
        release.set()


def test_passive_reads_do_not_replace_a_command_result(work, qtbot):
    queue, _, _ = work
    results = []
    queue.submit(JobName.ADJUST, lambda _: 1, results.append)
    qtbot.waitUntil(lambda: not queue.active)

    lane = queue.latest(JobPurpose.DISPLAY_POINTS, lambda value: lambda _: value,
                        lambda _value, worker: results.append(worker.result), options=RequestOptions(
            report_as="point files",
        ))
    lane.request(2)
    qtbot.waitUntil(lambda: lane.worker is None)

    assert results == [1, 2]
    assert queue.activity.result.title == "Adjust"


def test_stopping_a_worker_allows_the_same_request_to_restart(work, qtbot):
    queue, _, _ = work
    started, release = Event(), Event()
    cancelled_attempts, delivered = [], []

    def calculate(job):
        started.set()
        assert release.wait(10)
        cancelled_attempts.append(job.cancelled())
        return "read"

    lane = queue.latest(JobPurpose.DISPLAY_POINTS, lambda _value: calculate,
                        lambda _value, worker: delivered.append(worker.result))
    lane.request("same input")
    try:
        qtbot.waitUntil(started.is_set)
        lane.cancel(stop_running=True)
        lane.request("same input")
    finally:
        release.set()
    qtbot.waitUntil(lambda: lane.worker is None)

    assert cancelled_attempts == [True, False]
    assert delivered == ["read"]


def test_reuses_adopted_results_for_recent_selections(work, qtbot):
    queue, state, _ = work
    applied = []
    computed = []

    for selection in ("first", "second", "first"):
        inputs = state.request(JobName.OVERLAP_FACES, (selection,), ("original",))
        queue.submit(JobName.OVERLAP_FACES, lambda _, name=selection: computed.append(name) or name,
                     applied.append, options=JobOptions(inputs=inputs, reuse=True))
        qtbot.waitUntil(lambda: not queue.active)

    assert computed == ["first", "second"]
    assert applied == ["first", "second", "first"]


def test_result_reuse_checks_the_current_input_version(work, qtbot):
    queue, state, _ = work
    applied = []
    versions = ["original"]
    inputs = state.request(JobName.OVERLAP_FACES, versions=tuple(versions))
    queue.submit(JobName.OVERLAP_FACES, lambda _: 1, applied.append, options=JobOptions(
            inputs=inputs,
            reuse=True,
            versions=lambda: tuple(versions),
        ))
    qtbot.waitUntil(lambda: not queue.active)

    versions[0] = "replaced"
    queue.submit(JobName.OVERLAP_FACES, lambda _: 2, applied.append, options=JobOptions(
            inputs=inputs,
            reuse=True,
            versions=lambda: tuple(versions),
        ))
    qtbot.waitUntil(lambda: not queue.active)

    assert applied == [1]


def test_read_result_waits_until_editing_ends(work, qtbot):
    queue, _, _ = work
    applied = []
    lane = queue.latest(JobPurpose.FACE_MAP, lambda value: lambda _: value,
                        lambda value, job: applied.append(job.result))
    with queue.editing():
        lane.request("map")
        qtbot.waitUntil(lane.worker.isFinished)
        assert applied == []

    qtbot.waitUntil(lambda: lane.worker is None)
    assert applied == ["map"]


def test_drops_a_result_from_an_earlier_project(work, qtbot, tmp_path):
    queue, state, _ = work
    applied = []
    lane = queue.latest(JobPurpose.FACE_MAP, lambda value: lambda _: value,
                        lambda value, job: applied.append(job.result))
    state.open(tmp_path)
    with queue.editing():
        lane.request("map")
        qtbot.waitUntil(lane.worker.isFinished)
        state.open(tmp_path)
    qtbot.waitUntil(lambda: lane.worker is None)
    assert applied == []


def test_ending_a_job_cannot_replace_another_jobs_identical_status(qtbot):
    bar = QStatusBar()
    qtbot.addWidget(bar)
    status = WindowStatus(bar)
    old_job, current_job = object(), object()
    status.show("Reading …", owner=old_job)
    status.show("Reading …", owner=current_job)

    status.show("Cancelled", after=old_job)

    assert bar.currentMessage() == "Reading …"



def test_a_stale_failure_does_not_reach_the_request_callback(work, qtbot):
    from cloudet.gui.common.errors import UserError

    queue, _, _ = work
    accepted = [True]
    seen = []

    def fail(_cancelled):
        raise UserError("input no longer available")

    with queue.editing():
        queue.submit(JobName.CHECK, fail, lambda _: None, options=JobOptions(
                current=lambda: accepted[0],
                on_error=seen.append,
            ))
        qtbot.waitUntil(queue.active[JobName.CHECK].isFinished)
        accepted[0] = False

    qtbot.waitUntil(lambda: not queue.active)
    assert seen == []


def test_equal_inputs_keep_the_identity_of_the_running_request(work, qtbot):
    queue, _, _ = work
    first_inputs = ("scan", object())
    second_inputs = tuple(list(first_inputs))
    lane = queue.latest(JobPurpose.FACE_MAP, lambda value: lambda _: value, lambda *_: None)
    with queue.editing():
        lane.request(first_inputs)

        assert lane.request(second_inputs) is first_inputs

    qtbot.waitUntil(lambda: lane.worker is None)


def test_reused_result_waits_until_editing_ends(work, qtbot):
    queue, state, _ = work
    inputs = state.request(JobName.OVERLAP_FACES, versions=("original",))
    applied = []
    queue.submit(JobName.OVERLAP_FACES, lambda _: 1, applied.append, options=JobOptions(inputs=inputs, reuse=True))
    qtbot.waitUntil(lambda: not queue.active)

    with queue.editing():
        queue.submit(JobName.OVERLAP_FACES, lambda _: 2, applied.append, options=JobOptions(inputs=inputs, reuse=True))
        assert applied == [1]

    assert applied == [1, 1]


def test_reused_result_checks_version_after_editing_ends(work, qtbot):
    queue, state, _ = work
    versions = ["original"]
    inputs = state.request(JobName.OVERLAP_FACES, versions=tuple(versions))
    applied = []
    queue.submit(JobName.OVERLAP_FACES, lambda _: 1, applied.append, options=JobOptions(inputs=inputs, reuse=True))
    qtbot.waitUntil(lambda: not queue.active)

    with queue.editing():
        queue.submit(JobName.OVERLAP_FACES, lambda _: 2, applied.append, options=JobOptions(
                inputs=inputs,
                reuse=True,
                versions=lambda: tuple(versions),
            ))
        versions[0] = "changed"

    assert applied == [1]


def test_reused_result_is_not_delivered_after_close(work, qtbot):
    queue, state, closed = work
    inputs = state.request(JobName.OVERLAP_FACES)
    applied = []
    queue.submit(JobName.OVERLAP_FACES, lambda _: 1, applied.append, options=JobOptions(inputs=inputs, reuse=True))
    qtbot.waitUntil(lambda: not queue.active)

    with queue.editing():
        queue.submit(JobName.OVERLAP_FACES, lambda _: 2, applied.append, options=JobOptions(inputs=inputs, reuse=True))
        closed.set()
        queue.close()

    assert applied == [1]


def test_delivers_worker_progress_through_activity(work, qtbot):
    from PySide6.QtCore import QThread

    queue, _, _ = work
    release = Event()
    updates = []
    gui_thread = QThread.currentThread()

    def collect():
        updates.extend((entry.completed, entry.total, QThread.currentThread() == gui_thread)
                       for entry in queue.activity.running if entry.total is not None)

    def calculate(job):
        job.report_progress(2, 10)
        assert release.wait(10)

    queue.activity.changed.connect(collect)
    queue.submit(JobName.CHECK, calculate, lambda _: None)
    try:
        qtbot.waitUntil(lambda: bool(updates))
        assert updates == [(2, 10, True)]
    finally:
        release.set()
    qtbot.waitUntil(lambda: not queue.active)


def test_closing_queue_releases_the_stopped_workers_result(work, qtbot, monkeypatch):
    queue, _, _ = work
    started, stopped = Event(), Event()
    result = object()

    def calculate(job):
        started.set()
        assert stopped.wait(10)
        assert job.cancelled()
        return result

    published = []
    queue.submit(JobName.CHECK, calculate, published.append)
    worker = queue.active[JobName.CHECK]
    stop = worker.stop

    def signal_stop():
        stop()
        stopped.set()

    monkeypatch.setattr(worker, "stop", signal_stop)
    try:
        qtbot.waitUntil(started.is_set)
        queue.close()
    finally:
        stopped.set()

    assert not queue.active
    assert worker.result is None
    assert published == []


def test_closed_lane_ignores_a_late_request(work):
    queue, _, _ = work
    calls = []
    lane = queue.latest(JobPurpose.DISPLAY_POINTS, lambda request: calls.append(request), lambda *_: None)
    queue.close()
    lane.request("scan")

    assert calls == []
    assert lane.wanted is None



def test_a_record_read_and_an_edit_step_run_in_request_order(work, qtbot):
    queue, _, _ = work
    reading, release = Event(), Event()
    steps = []

    def read(_job):
        steps.append("read")
        reading.set()
        assert release.wait(10)

    def save():
        yield lambda: steps.append("save")

    lane = queue.latest(JobPurpose.FACE_MAP, lambda _inputs: read, lambda *_: None, options=RequestOptions(
            access=JobAccess.PROJECT_RECORDS,
        ))
    lane.request("face")
    try:
        qtbot.waitUntil(reading.is_set)
        queue.sequence.start("Save", save(), snapshot=lambda: (), apply=lambda done: done())
        assert steps == ["read"]
    finally:
        release.set()

    qtbot.waitUntil(lambda: not queue.sequence.busy, timeout=5_000)
    assert steps == ["read", "save"]
