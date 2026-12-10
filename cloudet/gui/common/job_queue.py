"""Run requests off thread and deliver current results outside an edit."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Callable

from PySide6.QtCore import Qt

from .errors import UserError, report_exception
from .input_gate import InputGate
from .jobs import Job, JobPurpose
from .work_sequence import WorkSequence
from .workers import Worker


# An operation waits for its own steps and the pick index. Display points
# and marker views also remain available while the user waits for an edit.
_DELIVER_DURING_EDIT = frozenset({
    JobPurpose.OPERATION_STEP, JobPurpose.PICK_INDEX, JobPurpose.DISPLAY_POINTS, JobPurpose.MARKER_VIEWS,
})


@dataclass(frozen=True)
class _Request:
    name: str
    calculate: Callable
    done: Callable
    inputs: object
    on_finished: Callable | None
    on_error: Callable | None
    error_label: str


class JobQueue:
    """Own active jobs, replacement requests and deferred UI deliveries."""

    def __init__(self, parent, project, *, deliver, closed, changed, on_input_blocked=None):
        self._parent = parent
        self._project = project
        self._deliver = deliver
        self._closed = closed
        self._changed = changed
        self.active = {}
        self._waiting = {}
        self._completed = []
        self._edit_depth = 0
        self.sequence = WorkSequence(parent, project, InputGate(parent, on_input_blocked),
                                     partial(self.launch, JobPurpose.OPERATION_STEP))
        self.sequence.finished.connect(self.flush)

    def submit(self, name, calculate, done, *, inputs=None, on_finished=None, on_error=None,
               error_label=None, queue=True):
        """Start a request or retain only its latest replacement."""
        if name in self.active and not queue:
            raise UserError(f"{name} is running already")
        if inputs is None:
            inputs = self._project.request(name)
        request = _Request(name, calculate, done, inputs, on_finished, on_error, error_label or name)
        if name in self.active:
            self._waiting[name] = request
        else:
            self._start(request)

    def _start(self, request):
        self.active[request.name] = self.launch(
            JobPurpose.REQUEST, request.calculate, lambda job: self._apply(job, request),
            report_as=request.name,
        )
        self._changed()

    def launch(self, purpose: JobPurpose, calculate, done, *, report_as=None):
        """Start a task and deliver its completion on the window's thread."""
        worker = Job(calculate, self._parent)
        worker.finished.connect(
            lambda: self._finish(worker, partial(self._deliver_result, worker, done, report_as), purpose),
            Qt.QueuedConnection,
        )
        worker.start()
        return worker

    @staticmethod
    def _deliver_result(worker, done, report_as):
        if report_as is not None and worker.error is not None:
            report_exception(worker.error, report_as)
        done(worker)

    def _apply(self, job, request):
        name = request.name
        if self.active.get(name) is not job:
            return
        del self.active[name]
        try:
            self._publish(job, request)
        finally:
            if request.on_finished is not None:
                request.on_finished()
            self._changed()

    def _publish(self, job, request):
        error = job.error
        waiting = self._waiting.pop(request.name, None)
        if waiting is not None and self._project.accepts(waiting.inputs):
            self._start(waiting)
            return
        if not self._project.accepts(request.inputs):
            return
        if error is None:
            request.done(job.result)
        else:
            if request.on_error is not None:
                request.on_error(error)
            raise UserError(f"{request.error_label}: {error}") from error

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
        for worker, done in completed:
            self._finish(worker, done, JobPurpose.REQUEST)

    def _finish(self, worker, done, purpose):
        if not self._closed():
            if (self.sequence.busy or self._edit_depth) and purpose not in _DELIVER_DURING_EDIT:
                self._completed.append((worker, done))
                return
            try:
                self._deliver(done)
            finally:
                worker.deleteLater()
        else:
            worker.deleteLater()

    def close(self):
        """Stop the project's work and wait for it before releasing the window."""
        self._waiting.clear()
        workers = self._parent.findChildren(Worker)
        for worker in workers:
            worker.stop()
        self.sequence.close()
        for worker in workers:
            worker.wait()
        self.flush()
