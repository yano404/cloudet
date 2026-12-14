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


def test_delivers_latest_waiting_request(work, qtbot):
    """Delivers only the latest waiting request."""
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


def test_rechecks_inputs_before_delivery(work, qtbot):
    """Rechecks the input version at delivery."""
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


def test_partial_updates_share_input_version(work):
    """Partial updates follow the same request version."""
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


def test_passive_read_keeps_command_result(work, qtbot):
    """Passive reads do not replace a command result."""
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


def test_stopped_request_can_restart(work, qtbot):
    """Stopping a worker allows the same request to restart."""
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


def test_reuses_recent_adopted_results(work, qtbot):
    """Reuses adopted results for recent selections."""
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


def test_reuse_checks_input_version(work, qtbot):
    """Result reuse checks the current input version."""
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


def test_read_waits_for_edit(work, qtbot):
    """Read result waits until editing ends."""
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


def test_drops_results_from_previous_project(work, qtbot, tmp_path):
    """Drops a result from an earlier project."""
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


def test_stale_read_has_no_completion(work, qtbot):
    """A replaced read cannot announce its result."""
    queue, _, _ = work
    bar = QStatusBar()
    qtbot.addWidget(bar)
    status = WindowStatus(bar)
    started, release = Event(), Event()

    def calculate(value):
        def read(_context):
            if value == "old":
                started.set()
                assert release.wait(timeout=10)
            return value
        return read

    lane = queue.latest(JobPurpose.FACE_MAP, calculate, lambda _, job: status.show(job.result))
    lane.request("old")
    try:
        qtbot.waitUntil(started.is_set)
        lane.request("new")
        status.show("Reading …")
    finally:
        release.set()
    messages = []
    bar.messageChanged.connect(messages.append)
    qtbot.waitUntil(lambda: lane.worker is None)
    assert messages == ["new"]


def test_stale_failure_skips_callback(work, qtbot):
    """A stale failure does not reach the request callback."""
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


def test_equal_inputs_reuse_running_request(work, qtbot):
    """Equal inputs keep the identity of the running request."""
    queue, _, _ = work
    first_inputs = ("scan", object())
    second_inputs = tuple(list(first_inputs))
    lane = queue.latest(JobPurpose.FACE_MAP, lambda value: lambda _: value, lambda *_: None)
    with queue.editing():
        lane.request(first_inputs)

        assert lane.request(second_inputs) is first_inputs

    qtbot.waitUntil(lambda: lane.worker is None)


def test_reused_result_waits_for_edit(work, qtbot):
    """Reused result waits until editing ends."""
    queue, state, _ = work
    inputs = state.request(JobName.OVERLAP_FACES, versions=("original",))
    applied = []
    queue.submit(JobName.OVERLAP_FACES, lambda _: 1, applied.append, options=JobOptions(inputs=inputs, reuse=True))
    qtbot.waitUntil(lambda: not queue.active)

    with queue.editing():
        queue.submit(JobName.OVERLAP_FACES, lambda _: 2, applied.append, options=JobOptions(inputs=inputs, reuse=True))
        assert applied == [1]

    assert applied == [1, 1]


def test_reuse_rechecks_after_edit(work, qtbot):
    """Reused result checks version after editing ends."""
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


def test_closing_drops_reused_result(work, qtbot):
    """Reused result is not delivered after close."""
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


def test_activity_delivers_worker_progress(work, qtbot):
    """Delivers worker progress through activity."""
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


def test_closing_releases_worker_result(work, qtbot, monkeypatch):
    """Closing queue releases the stopped workers result."""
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



def test_window_close_refuses_launch(work):
    queue, _, closed = work
    closed.set()

    assert queue.launch(JobPurpose.DISPLAY_POINTS, lambda _: pytest.fail("started"), lambda _: None) is None


def test_window_close_refuses_operation(work):
    queue, _, closed = work

    def steps():
        pytest.fail("started")
        yield

    closed.set()
    queue.sequence.start("Save", steps(), snapshot=lambda: (), apply=lambda resume: resume())

    assert not queue.sequence.busy


def test_project_work_keeps_request_order(work, qtbot):
    """A record read and an edit step run in request order."""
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
