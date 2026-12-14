"""Run an input-owning operation as GUI steps separated by background work."""

from collections.abc import Callable, Generator
from concurrent.futures import Future
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, Signal, Slot


@dataclass(frozen=True)
class _Sequence:
    name: str
    steps: Generator
    snapshot: Callable
    apply: Callable
    completed: Callable | None


class WorkSequence(QObject):
    """Resume an operation only if its project and inputs still match."""

    finished = Signal()
    _future_ready = Signal(object)

    def __init__(self, parent, project, input_gate, launch, accepts, activity, status, *, closed):
        super().__init__(parent)
        self._project = project
        self._gate = input_gate
        self._launch = launch
        self._accepts = accepts
        self._activity = activity
        self._status = status
        self._closed = closed
        self._work = None
        self._failure = None
        self._sequence = None
        self._future = None
        self._request = None
        self._future_ready.connect(self._future_finished, Qt.QueuedConnection)

    @property
    def busy(self) -> bool:
        """Whether an operation still owns the window's input."""
        return self._sequence is not None

    @property
    def work_title(self):
        """Give the status bar the same title as the input-owning operation."""
        return self._activity.title_for(self._work)

    def start(self, name, steps, *, snapshot, apply, completed=None):
        """Take input ownership until the operation ends."""
        if self._closed():
            steps.close()
            return
        if self.busy:
            raise RuntimeError("an operation is already running")
        self._sequence = _Sequence(name, steps, snapshot, apply, completed)
        self._gate.hold()
        self._resume()

    def _resume(self, result=None, error=None):
        sequence = self._sequence
        previous_status = self._status()
        try:
            if error is not None:
                self.report_failure("", str(error))
            computation = sequence.steps.send(result) if error is None else sequence.steps.throw(error)
            if self._work is None:
                current_status = self._status()
                title = current_status[1] if current_status != previous_status else sequence.name
                self._work = self._activity.begin(title.rstrip(" .…") or sequence.name)
            self._request = self._project.request(sequence.name, versions=(sequence.snapshot(),))
            if isinstance(computation, Future):
                self._future = computation
                computation.add_done_callback(self._future_ready.emit)
            elif self._launch(lambda _job: computation(), self._computed) is None and self._sequence is sequence:
                self._release(cancelled=True)
        except StopIteration:
            self._release()
            if sequence.completed is not None:
                sequence.completed()
        except BaseException as caught:
            self.report_failure("", str(caught))
            self._release()
            raise

    def report_failure(self, caption, reason):
        """Keep an application's explanation of a failed part of this operation."""
        if self.busy:
            self._failure = caption, reason

    def _computed(self, worker):
        self._apply(worker.result, worker.error)

    @Slot(object)
    def _future_finished(self, future):
        if future is not self._future:
            return
        self._future = None
        try:
            result = future.result()
        except Exception as error:
            self._apply(None, error)
        else:
            self._apply(result, None)

    def _apply(self, result, error):
        sequence = self._sequence
        if sequence is None:
            return
        request = self._request
        try:
            current = self._accepts(request, lambda: (sequence.snapshot(),))
        except BaseException:
            self._release(cancelled=True)
            raise
        if not current:
            self._release(cancelled=True)
            return
        sequence.apply(lambda: self._resume(result, error))

    def _release(self, *, cancelled=False):
        sequence, self._sequence = self._sequence, None
        self._request = None
        self._future = None
        token, self._work = self._work, None
        (failure, reason), self._failure = self._failure or (None, ""), None
        self._gate.release()
        try:
            sequence.steps.close()
        finally:
            self._activity.finish(token, cancelled=cancelled, failure=failure, detail=reason)
            self.finished.emit()

    def close(self):
        """Cancel delivery and release ownership before the window closes."""
        if self.busy:
            self._release(cancelled=True)
