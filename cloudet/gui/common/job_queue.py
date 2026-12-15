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
from .jobs import Job, JobAccess, JobName, JobOptions, JobPurpose, RequestOptions
from .one_at_a_time import OneAtATime
from .work_activity import WorkActivity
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
    options: JobOptions
    error_label: str
    label: str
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

    def __init__(self, start, generation, calculate, adopt, options: RequestOptions, finish_status):
        self._start_worker = start
        self._generation = generation
        self._calculate = calculate
        self._adopt = adopt
        self._options = options
        self._finish_status = finish_status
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
        generation = self._generation()
        if generation is None:
            return inputs
        ticket = _Ticket(inputs, generation, self._attempt)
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
            try:
                self._discard(waiting.inputs)
            finally:
                self._finish_status(waiting.inputs)

    def _discard(self, inputs):
        if self._options.discarded is not None:
            self._options.discarded(inputs)

    def _is_current(self, ticket):
        return ticket.generation == self._generation() and (
            self._options.current is None or self._options.current(ticket.inputs)
        )

    def _start(self, ticket):
        if not self._is_current(ticket):
            self._order.cancel()
            self._order.done(ticket)
            try:
                self._discard(ticket.inputs)
            finally:
                self._finish_request(ticket.inputs)
            return
        inputs = ticket.inputs
        try:
            if self._options.began is not None:
                self._options.began(inputs)
            calculate = self._calculate(inputs)
            worker = self._start_worker(inputs, calculate, lambda worker: self._complete(ticket, worker))
        except BaseException:
            if self._order.running is ticket:
                self._order.cancel()
                self._finish_request(inputs)
            raise
        if self._order.running is ticket:
            self.worker = worker

    def _complete(self, ticket, worker):
        if self._order.running is not ticket:
            return False
        self.worker = None
        inputs = ticket.inputs
        try:
            if self._options.remember is not None and ticket.generation == self._generation() and worker.error is None:
                self._options.remember(inputs, worker.result)
            latest = self._order.done(ticket)
            current = latest and self._is_current(ticket)
            if current:
                self._adopt(inputs, worker)
            else:
                self._discard(inputs)
            return current
        finally:
            self._finish_request(inputs)

    def _finish_request(self, inputs):
        try:
            if self._options.finished is not None:
                self._options.finished(inputs)
        finally:
            self._finish_status(inputs)


class JobQueue:
    """Own active jobs, replacement requests and deferred UI deliveries."""

    def __init__(self, parent, project, *, deliver, closed, changed, on_input_blocked=None,
                 status=None):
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
                                     self.activity, status, closed=self._closed)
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

    def _request_generation(self):
        return None if self._closed() else self._project.project_generation

    def latest(self, purpose, calculate, adopt, *, options: RequestOptions = RequestOptions(),
               status_owner=lambda request: request):
        """Create a request lane with shared replacement, validation and delivery rules."""
        def start(inputs, compute, done):
            if options.retained is not None and (saved := options.retained(inputs)) is not None:
                self._deliver_when_ready(partial(done, saved), purpose)
                return None
            title = options.label(inputs) if options.label is not None else None
            labels = options.progress_labels(inputs) if options.progress_labels is not None else None
            return self.launch(purpose, compute, done, access=options.access, report_as=options.report_as,
                               label=title, progress_labels=labels)

        def finish_status(inputs):
            if self._status is not None:
                self._status.clear_owned(status_owner(inputs))

        lane = JobRequests(start, self._request_generation, calculate, adopt, options, finish_status)
        self._requests.append(lane)
        return lane

    @contextmanager
    def preparing_requests(self):
        """Release only the request lanes created by a workspace that failed to build."""
        first = len(self._requests)
        try:
            yield
        except BaseException:
            added = self._requests[first:]
            for lane in added:
                lane.cancel(stop_running=True)
                lane.close()
            del self._requests[first:]
            for name, lane in tuple(self._named.items()):
                if lane in added:
                    self._named.pop(name)
                    self._saved.pop(name, None)
            raise

    def submit(self, name: JobName, calculate, done, *, options: JobOptions = JobOptions()):
        """Start a named calculation that receives a JobContext."""
        if self._closed():
            return
        rejection_label = _REJECTION_LABELS.get(name, name.value)
        lane = self._named.get(name)
        if lane is None:
            lane = self.latest(
                JobPurpose.REQUEST, lambda request: request.calculate, self._publish,
                status_owner=lambda request: request.inputs,
                options=RequestOptions(
                    access=JobAccess.PROJECT_RECORDS, current=self._named_current, discarded=self._named_discarded,
                    finished=self._named_finished, report_as=rejection_label, label=lambda request: request.label,
                    retained=lambda request: request.saved, progress_labels=lambda request: request.options.progress_labels,
                ),
            )
            self._named[name] = lane
        if lane.worker is not None and options.reject_if_running:
            raise UserError(f"{rejection_label} is running already")
        inputs = self._project.request(name) if options.inputs is None else options.inputs
        saved = None
        if options.reuse:
            results = self._saved.setdefault(name, deque(maxlen=_RETAINED_RESULTS_PER_COMMAND))
            saved = next((result for result in reversed(results) if result.inputs == inputs), None)
            done = partial(self._save_result, results, inputs, done)
        idle = lane.worker is None
        label = options.activity_title or _COMMAND_TITLES[name]
        lane.request(_Request(calculate, done, inputs, options, options.error_label or rejection_label, label, saved))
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
        return self.accepts(request.inputs, request.options.versions) and (request.options.current is None or request.options.current())

    def _named_discarded(self, request):
        if not self._closed() and request.options.on_outdated is not None and self.accepts(request.inputs):
            request.options.on_outdated()

    def _named_finished(self, request):
        if request.options.on_finished is not None:
            request.options.on_finished()
        self._changed()

    @staticmethod
    def _publish(request, job):
        if job.error is None:
            request.done(job.result)
            return
        if request.options.on_error is not None:
            request.options.on_error(job.error)
        if request.options.error_feedback is not None:
            request.options.error_feedback(f"error: {request.error_label}: {job.error}")
            return
        raise UserError(f"{request.error_label}: {job.error}") from job.error

    def launch(self, purpose: JobPurpose, calculate, done, *, access=JobAccess.INDEPENDENT, report_as=None,
               label=None, progress_labels=None):
        """Start a task and deliver its completion on the window's thread."""
        if self._closed():
            return None
        worker = Job(calculate, self._parent, retiring=self._closed)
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
