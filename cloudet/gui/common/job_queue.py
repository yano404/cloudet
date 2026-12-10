"""Run requests off thread and deliver current results outside an edit."""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

from .errors import UserError, report_exception
from .jobs import Job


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

    def __init__(self, parent, project, *, deliver, blocked, closed, changed):
        self._parent = parent
        self._project = project
        self._deliver = deliver
        self._blocked = blocked
        self._closed = closed
        self._changed = changed
        self.active = {}
        self._waiting = {}
        self._completed = []
        self._edit_depth = 0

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
        job = Job(request.calculate, self._parent)
        self.active[request.name] = job
        job.finished.connect(lambda: self.finish(job, lambda: self._apply(job, request)))
        job.start()
        self._changed()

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
        if error is not None and not isinstance(error, (OSError, ValueError, MemoryError)):
            report_exception(error, request.name)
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
        if self._blocked() or self._edit_depth:
            return
        completed, self._completed = self._completed, []
        for worker, done in completed:
            self.finish(worker, done)

    def finish(self, worker, done):
        """Deliver a completed worker's result and release it."""
        if not self._closed() and (self._blocked() or self._edit_depth):
            self._completed.append((worker, done))
            return
        try:
            if not self._closed():
                self._deliver(done)
        finally:
            worker.deleteLater()
