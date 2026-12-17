"""Run an input-owning operation as GUI steps separated by background work."""

from collections.abc import Callable, Generator
from concurrent.futures import Future
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, Signal, Slot


@dataclass(frozen=True)
class CancellableStep:
    """Name the current work and give its calculation the job context."""

    title: str
    calculate: Callable
    publishes_result: bool = False  # A committed result still has to reach the view after a stop.


@dataclass(frozen=True)
class _Sequence:
    name: str
    steps: Generator
    snapshot: Callable
    apply: Callable
    completed: Callable | None
    wrap_calculation: Callable | None
    on_requested_close: Callable | None


class WorkSequence(QObject):
    """Resume an operation only if its project and inputs still match."""

    finished = Signal()
    _future_ready = Signal(object)

    def __init__(self, parent, project, input_gate, launch, accepts, activity, status, *, closed):
        super().__init__(parent)
        self._project = project
        self._gate = input_gate
        self._gate.on_window_close = self._remember_close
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
        self._interruptible = None
        self._stop_button = None
        self._after_stop = None
        self._close_requested = False
        self._future_ready.connect(self._future_finished, Qt.QueuedConnection)

    @property
    def busy(self) -> bool:
        """Whether an operation still owns the window's input."""
        return self._sequence is not None

    @property
    def work_title(self):
        """Give the status bar the same title as the input-owning operation."""
        return self._activity.title_for(self._work)

    def bind_stop_button(self, button):
        """Keep the shared Stop control available during cancellable work."""
        self._stop_button = button
        button.clicked.connect(self.request_cancellation)

    def request_cancellation(self, *, then=None):
        """Ask the running step to stop and optionally continue at its boundary."""
        if self._interruptible is None:
            return False
        worker, _ = self._interruptible
        if then is not None:
            self._after_stop = then
        if not worker.cancel:
            worker.stop()
            if self._stop_button is not None:
                self._stop_button.setEnabled(False)
            self._show_step("Stopping …")
        return True

    def _remember_close(self):
        if self._sequence is not None and self._sequence.on_requested_close is not None and self._interruptible is None:
            self._close_requested = True

    def start(self, name, steps, *, snapshot, apply, completed=None, wrap_calculation=None, on_requested_close=None):
        """Take input ownership until the operation ends."""
        if self._closed():
            steps.close()
            return
        if self.busy:
            raise RuntimeError("an operation is already running")
        self._sequence = _Sequence(name, steps, snapshot, apply, completed, wrap_calculation, on_requested_close)
        self._gate.hold()
        self._resume()

    def _resume(self, result=None, error=None):
        sequence = self._sequence
        previous_status = self._snapshot_status()
        try:
            if error is not None:
                self.report_failure("", str(error))
            computation = sequence.steps.send(result) if error is None else sequence.steps.throw(error)
            self._describe_step(computation, sequence.name, previous_status)
            self._request = self._project.request(sequence.name, versions=(sequence.snapshot(),))
            if isinstance(computation, Future):
                self._future = computation
                computation.add_done_callback(self._future_ready.emit)
            else:
                self._start_step(computation)
        except StopIteration:
            close = sequence.on_requested_close if self._close_requested and self._failure is None else None
            self._release()
            if sequence.completed is not None:
                sequence.completed()
            if close is not None and not self.busy and not self._closed():
                close()
        except BaseException as caught:
            self.report_failure("", str(caught))
            self._release()
            raise

    def _snapshot_status(self):
        return self._status.snapshot() if self._status is not None else (0, "")

    def _describe_step(self, computation, name, previous_status):
        current_status = self._snapshot_status()
        title = current_status[1] if current_status != previous_status else name
        if isinstance(computation, CancellableStep):
            title = computation.title
        if self._work is None:
            self._work = self._activity.begin(title.rstrip(" .…") or name)
        elif isinstance(computation, CancellableStep):
            self._activity.title_step(self._work, title)
        if isinstance(computation, CancellableStep):
            self._show_step(f"{title} …")

    def _show_step(self, message):
        if self._status is not None:
            self._status.show_owned(self._work, message, immediate=True)

    def _start_step(self, computation):
        cancellable = isinstance(computation, CancellableStep)
        calculate = computation.calculate if cancellable else lambda _job: computation()
        sequence = self._sequence
        if sequence.wrap_calculation is not None:
            calculate = sequence.wrap_calculation(calculate)
        worker = self._launch(calculate, self._computed)
        if worker is None:
            if self._sequence is sequence:
                self._release(cancelled=True)
        elif cancellable:
            self._interruptible = worker, computation
            if self._stop_button is not None:
                self._gate.stop_control = self._stop_button
                self._stop_button.setEnabled(True)
                self._stop_button.show()

    def report_failure(self, caption, reason):
        """Keep an application's explanation of a failed part of this operation."""
        if self.busy:
            self._failure = caption, reason

    def _computed(self, worker):
        if self._interruptible is not None and worker is self._interruptible[0]:
            _, step = self._interruptible
            self._hide_stop()
            if worker.cancel and worker.error is None and (worker.result is None or not step.publishes_result):
                self._release(cancelled=True)
                return
        self._apply(worker.result, worker.error)

    def _hide_stop(self):
        self._interruptible = None
        self._gate.stop_control = None
        if self._stop_button is not None:
            self._stop_button.hide()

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
        after_stop, self._after_stop = self._after_stop, None
        self._close_requested = False
        self._hide_stop()
        self._gate.release()
        try:
            sequence.steps.close()
        finally:
            if self._status is not None:
                self._status.clear_owned(token)
            self._activity.finish(token, cancelled=cancelled, failure=failure, detail=reason)
            self.finished.emit()
            if after_stop is not None and not self._closed():
                after_stop()

    def close(self):
        """Cancel delivery and release ownership before the window closes."""
        if self.busy:
            self._release(cancelled=True)
