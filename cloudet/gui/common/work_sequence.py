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


class WorkSequence(QObject):
    """Resume an operation only if its project and inputs still match."""

    finished = Signal()
    _future_ready = Signal(object)

    def __init__(self, parent, project, input_gate, launch, accepts):
        super().__init__(parent)
        self._project = project
        self._gate = input_gate
        self._launch = launch
        self._accepts = accepts
        self._sequence = None
        self._future = None
        self._request = None
        self._future_ready.connect(self._future_finished, Qt.QueuedConnection)

    @property
    def busy(self) -> bool:
        """Whether an operation still owns the window's input."""
        return self._sequence is not None

    def start(self, name, steps, *, snapshot, apply):
        """Take input ownership until the operation ends."""
        if self.busy:
            raise RuntimeError("an operation is already running")
        self._sequence = _Sequence(name, steps, snapshot, apply)
        self._gate.hold()
        self._resume()

    def _resume(self, result=None, error=None):
        sequence = self._sequence
        try:
            computation = sequence.steps.send(result) if error is None else sequence.steps.throw(error)
            self._request = self._project.request(sequence.name, versions=(sequence.snapshot(),))
            if isinstance(computation, Future):
                self._future = computation
                computation.add_done_callback(self._future_ready.emit)
            else:
                self._launch(lambda _cancelled: computation(), self._computed)
        except StopIteration:
            self._release()
        except BaseException:
            self._release()
            raise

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
            self._release()
            raise
        if not current:
            self._release()
            return
        sequence.apply(lambda: self._resume(result, error))

    def _release(self):
        sequence, self._sequence = self._sequence, None
        self._request = None
        self._future = None
        self._gate.release()
        try:
            sequence.steps.close()
        finally:
            self.finished.emit()

    def close(self):
        """Cancel delivery and release ownership before the window closes."""
        if self.busy:
            self._release()
