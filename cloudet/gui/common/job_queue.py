"""Run requests off thread and deliver current results outside an edit."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Callable

from PySide6.QtCore import Qt

from .errors import UserError, report_exception
from .input_gate import InputGate
from .jobs import Job, JobAccess, JobName, JobPurpose
from .one_at_a_time import OneAtATime
from .work_activity import ProgressLabels, WorkActivity, computing_title
from .work_sequence import WorkSequence
from .workers import ComputeWorker, Worker


# An operation waits for its own steps and the pick index. Display points
# and marker views also remain available while the user waits for an edit.
_DELIVER_DURING_EDIT = frozenset({
    JobPurpose.OPERATION_STEP, JobPurpose.PICK_INDEX, JobPurpose.DISPLAY_POINTS, JobPurpose.MARKER_VIEWS,
})
_RETAINED_RESULTS_PER_COMMAND = 3  # Revisit a few selections without retaining all their point arrays.

_COMMAND_TITLES = {
    JobName.ADJUST: "Adjust",
    JobName.PRECHECK: "Pre-check",
    JobName.CHECK: "Check",
    JobName.COMPARE: "Compare",
    JobName.COMPUTE_OVERLAPS: "Compute overlaps",
    JobName.REVIEW: "Review",
    JobName.OVERLAP_FACES: "Find overlap faces",
    JobName.OVERLAP_RESIDUALS: "Compare overlap faces",
    JobName.REGISTER_SETTINGS: "Register settings effects",
}
_REJECTION_LABELS = {
    JobName.OVERLAP_FACES: "look",
    JobName.OVERLAP_RESIDUALS: "faced",
}

@dataclass(frozen=True, eq=False)
class _Request:
    calculate: Callable
    done: Callable
    inputs: object
    on_finished: Callable | None
    on_error: Callable | None
    error_label: str
    versions: Callable | None
    current: Callable | None
    on_outdated: Callable | None
    label: str
    progress_labels: ProgressLabels | None
    saved: _SavedResult | None


@dataclass(frozen=True)
class _Ticket:
    inputs: object
    generation: int
    attempt: object


@dataclass(frozen=True, eq=False)
class _SavedResult:
    inputs: object
    result: object
    error = None


class JobRequests:
    """Run one request at a time and publish only the current inputs."""

    def __init__(self, start, generation, calculate, adopt, *, current, began, discarded, remember, finished):
        self._start_worker = start
        self._generation = generation
        self._calculate = calculate
        self._adopt = adopt
        self._current = current
        self._began = began
        self._discarded = discarded
        self._remember = remember
        self._finished = finished
        self._order = OneAtATime(self._start)
        self._attempt = object()
        self.worker = None

    @property
    def wanted(self):
        """Inputs currently wanted, whether running or waiting."""
        ticket = self._order.wanted
        return ticket.inputs if ticket is not None else None

    def request(self, inputs):
        """Request these inputs, returning the identity of the work that can deliver them."""
        ticket = _Ticket(inputs, self._generation(), self._attempt)
        running = self._order.running
        if running is not None and running == ticket:
            ticket = running
        self._discard_waiting(unless=ticket)
        self._order.request(ticket)
        return ticket.inputs

    def accepts(self, inputs):
        """Check whether an intermediate result still belongs to the active request."""
        ticket = self._order.wanted
        return ticket is not None and ticket.inputs == inputs and self._is_current(ticket)

    def cancel(self, *, stop_running=False):
        """Forget the request and optionally ask the worker to stop early."""
        self._discard_waiting()
        self._order.cancel()
        if stop_running and self.worker is not None:
            self._attempt = object()
            self.worker.stop()

    def close(self):
        """Release the lane's tickets and worker when deliveries have stopped."""
        self._order.close()
        self.worker = None

    def _discard_waiting(self, *, unless=None):
        waiting = self._order.wanted
        if waiting is not None and waiting != self._order.running and waiting != unless:
            self._discard(waiting.inputs)

    def _discard(self, inputs):
        if self._discarded is not None:
            self._discarded(inputs)

    def _is_current(self, ticket):
        return ticket.generation == self._generation() and (
            self._current is None or self._current(ticket.inputs)
        )

    def _start(self, ticket):
        if not self._is_current(ticket):
            self._order.cancel()
            self._order.done(ticket)
            self._discard(ticket.inputs)
            if self._finished is not None:
                self._finished(ticket.inputs)
            return
        inputs = ticket.inputs
        if self._began is not None:
            self._began(inputs)
        calculate = self._calculate(inputs)
        worker = self._start_worker(inputs, calculate, lambda worker: self._complete(ticket, worker))
        if self._order.running is ticket:
            self.worker = worker

    def _complete(self, ticket, worker):
        self.worker = None
        inputs = ticket.inputs
        try:
            if self._remember is not None and ticket.generation == self._generation() and worker.error is None:
                self._remember(inputs, worker.result)
            latest = self._order.done(ticket)
            current = latest and self._is_current(ticket)
            if current:
                self._adopt(inputs, worker)
            else:
                self._discard(inputs)
            return current
        finally:
            if self._finished is not None:
                self._finished(inputs)


class JobQueue:
    """Own active jobs, replacement requests and deferred UI deliveries."""

    def __init__(self, parent, project, *, deliver, closed, changed, on_input_blocked=None,
                 status=lambda: (0, "")):
        self._parent = parent
        self._project = project
        self._deliver = deliver
        self._window_closed = closed
        self._retired = False
        self._changed = changed
        self._status = status
        self._named = {}
        self._saved = {}
        self._requests = []
        self._project_workers = deque()
        self._completed = []
        self._edit_depth = 0
        self.activity = WorkActivity(parent)
        self.sequence = WorkSequence(parent, project, InputGate(parent, on_input_blocked),
                                     partial(self.launch, JobPurpose.OPERATION_STEP, access=JobAccess.PROJECT_RECORDS), self.accepts,
                                     self.activity, status)
        self.sequence.finished.connect(self.flush)

    @property
    def active(self):
        """Named commands whose results have not been delivered."""
        return {name: lane.worker for name, lane in self._named.items() if lane.worker is not None}

    def accepts(self, inputs, versions=None):
        """Check the current request and, when supplied, its freshly read input versions."""
        return not self._closed() and self._project.accepts(inputs) and (versions is None or inputs.versions == versions())

    def _closed(self):
        return self._retired or self._window_closed()

    def latest(self, purpose, calculate, adopt, *, access=JobAccess.INDEPENDENT, current=None, began=None, discarded=None,
               remember=None, finished=None, report_as=None, label=None, retained=None, progress_labels=None):
        """Create a request lane with shared replacement, validation and delivery rules."""
        def start(inputs, compute, done):
            if retained is not None and (saved := retained(inputs)) is not None:
                self._deliver_when_ready(partial(done, saved), purpose)
                return None
            title = label(inputs) if label is not None else None
            labels = progress_labels(inputs) if progress_labels is not None else None
            return self.launch(purpose, compute, done, access=access, report_as=report_as, label=title, progress_labels=labels)

        lane = JobRequests(
            start, lambda: self._project.project_generation,
            calculate, adopt, current=current, began=began, discarded=discarded,
            remember=remember, finished=finished,
        )
        self._requests.append(lane)
        return lane

    def submit(self, name: JobName, calculate, done, *, inputs=None, on_finished=None, on_error=None,
               error_label=None, reject_if_running=False, versions=None, current=None, on_outdated=None, reuse=False,
               progress_labels=None):
        """Start a named calculation that receives a JobContext."""
        if self._closed():
            return
        rejection_label = _REJECTION_LABELS.get(name, name.value)
        lane = self._named.get(name)
        if lane is None:
            lane = self.latest(
                JobPurpose.REQUEST, lambda request: request.calculate, self._publish, access=JobAccess.PROJECT_RECORDS,
                current=self._named_current, discarded=self._named_discarded,
                finished=self._named_finished, report_as=rejection_label, label=lambda request: request.label,
                retained=lambda request: request.saved,
                progress_labels=lambda request: request.progress_labels,
            )
            self._named[name] = lane
        if lane.worker is not None and reject_if_running:
            raise UserError(f"{rejection_label} is running already")
        if inputs is None:
            inputs = self._project.request(name)
        saved = None
        if reuse:
            results = self._saved.setdefault(name, deque(maxlen=_RETAINED_RESULTS_PER_COMMAND))
            saved = next((result for result in reversed(results) if result.inputs == inputs), None)
            done = partial(self._save_result, results, inputs, done)
        idle = lane.worker is None
        label = computing_title(_COMMAND_TITLES[name], self._status()[1])
        lane.request(_Request(calculate, done, inputs, on_finished, on_error, error_label or rejection_label,
                              versions, current, on_outdated, label, progress_labels, saved))
        if idle:
            self._changed()

    @staticmethod
    def _save_result(results, inputs, done, value):
        done(value)
        if value is not None:
            previous = next((result for result in results if result.inputs == inputs), None)
            if previous is not None:
                results.remove(previous)
            results.append(_SavedResult(inputs, value))

    def _named_current(self, request):
        return self.accepts(request.inputs, request.versions) and (request.current is None or request.current())

    def _named_discarded(self, request):
        if not self._closed() and request.on_outdated is not None and self.accepts(request.inputs):
            request.on_outdated()

    def _named_finished(self, request):
        if request.on_finished is not None:
            request.on_finished()
        self._changed()

    @staticmethod
    def _publish(request, job):
        if job.error is None:
            request.done(job.result)
            return
        if request.on_error is not None:
            request.on_error(job.error)
        raise UserError(f"{request.error_label}: {job.error}") from job.error

    def launch(self, purpose: JobPurpose, calculate, done, *, access=JobAccess.INDEPENDENT, report_as=None,
               label=None, progress_labels=None):
        """Start a task and deliver its completion on the window's thread."""
        worker = Job(calculate, self._parent)
        token = self.activity.begin(label, progress_labels=progress_labels) if label is not None else None
        if token is not None:
            worker.progress.connect(partial(self.activity.report, token), Qt.QueuedConnection)
        worker.finished.connect(
            lambda: self._worker_finished(worker, partial(self._deliver_result, worker, done, report_as, token), purpose),
            Qt.QueuedConnection,
        )
        if access is JobAccess.PROJECT_RECORDS:
            self._project_workers.append(worker)
            if len(self._project_workers) == 1:
                worker.start()
        else:
            worker.start()
        return worker

    def _worker_finished(self, worker, done, purpose):
        """Release the project record queue only after the preceding job has finished."""
        try:
            self._finish(worker, done, purpose)
        finally:
            if self._project_workers and self._project_workers[0] is worker:
                self._project_workers.popleft()
                if self._project_workers and not self._closed():
                    self._project_workers[0].start()

    def _deliver_result(self, worker, done, report_as, token):
        try:
            if report_as is not None and worker.error is not None:
                report_exception(worker.error, report_as)
            adopted = done(worker)
        except BaseException:
            self.activity.finish(token, failure="")
            raise
        self.activity.finish(token, cancelled=worker.cancel or adopted is False,
                             failure="" if worker.error is not None else None)

    @contextmanager
    def editing(self):
        """Hold completed results until the current edit leaves its boundary."""
        self._edit_depth += 1
        try:
            yield
        finally:
            self._edit_depth -= 1
            self.flush()

    def flush(self):
        """Deliver queued results when their consumer can receive them."""
        if self.sequence.busy or self._edit_depth:
            return
        completed, self._completed = self._completed, []
        for done, purpose, cleanup in completed:
            self._deliver_when_ready(done, purpose, cleanup)

    def _finish(self, worker, done, purpose):
        self._deliver_when_ready(done, purpose, worker.deleteLater)

    def _deliver_when_ready(self, done, purpose, cleanup=None):
        if not self._closed() and (self.sequence.busy or self._edit_depth) and purpose not in _DELIVER_DURING_EDIT:
            self._completed.append((done, purpose, cleanup))
            return
        try:
            if not self._closed():
                self._deliver(done)
        finally:
            if cleanup is not None:
                cleanup()

    def close(self):
        """Stop the project's work and wait for it before releasing the window."""
        if self._retired:
            return
        self._retired = True
        for lane in self._requests:
            lane.cancel()
        workers = self._parent.findChildren(Worker)
        for worker in workers:
            worker.stop()
        self.sequence.close()
        self.activity.clear()
        for worker in workers:
            worker.wait()
            if isinstance(worker, ComputeWorker):
                worker.release()
        for lane in self._requests:
            lane.close()
        self._requests.clear()
        self._project_workers.clear()
        self._named.clear()
        self._saved.clear()
        self.flush()
