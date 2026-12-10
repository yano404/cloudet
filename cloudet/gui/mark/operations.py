"""Run Mark computations between short steps on the GUI thread."""

from __future__ import annotations

from collections.abc import Callable, Generator
from concurrent.futures import Future
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtWidgets import QApplication

from cloudet.gui.common.jobs import Job


@dataclass(frozen=True, eq=False)
class MarkInputs:
    """The opened scan, immutable edit document and parameters used by a request."""

    scan: str | None
    points: object
    document: object
    parameters: tuple

    def __eq__(self, other):
        if not isinstance(other, MarkInputs):
            return NotImplemented
        return (self.scan == other.scan and self.points is other.points and self.document is other.document
                and self.parameters == other.parameters)


class MarkOperations(QObject):
    """An operation yields each computation and resumes on the worker's completion."""

    finished = Signal()
    _index_completed = Signal(object)

    def __init__(self, parent, project_state, snapshot, execute, input_gate):
        super().__init__(parent)
        self.project_state = project_state
        self.snapshot = snapshot
        self.execute = execute
        self.input_gate = input_gate
        self._steps: Generator | None = None
        self._worker: Job | None = None
        self._index_result: Future | None = None
        self._request = None
        self._index_completed.connect(self._indexed, Qt.QueuedConnection)

    @property
    def busy(self) -> bool:
        """Whether the operation still owns the window's input."""
        return self._steps is not None

    def start(self, steps: Generator) -> None:
        """Start delivering steps on the GUI thread."""
        if self.busy:
            raise RuntimeError("a Mark operation is already running")
        self._steps = steps
        QApplication.instance().installEventFilter(self.input_gate)
        self._resume()

    def _resume(self, result=None, error=None) -> None:
        try:
            computation: Callable | Future = self._steps.throw(error) if error is not None else self._steps.send(result)
            versions = (self.snapshot(),)
            self._request = self.project_state.request("mark operation", versions=versions)
            if isinstance(computation, Future):
                self._index_result = computation
                computation.add_done_callback(self._index_completed.emit)
            else:
                self._worker = Job(lambda _cancelled: computation(), self)
                self._worker.finished.connect(self._computed, Qt.QueuedConnection)
                self._worker.start()
        except StopIteration:
            self._release()
        except BaseException:
            self._release()
            raise

    @Slot()
    def _computed(self) -> None:
        worker = self._worker
        self._worker = None
        try:
            self._apply_result(worker.result, worker.error)
        finally:
            worker.deleteLater()

    @Slot(object)
    def _indexed(self, future) -> None:
        if future is not self._index_result:
            return
        self._index_result = None
        try:
            index = future.result()
        except Exception as error:
            self._apply_result(None, error)
        else:
            self._apply_result(index, None)

    def _apply_result(self, result, error) -> None:
        if self._steps is None:
            return
        request = self._request
        if not self.project_state.accepts(request) or request.versions != (self.snapshot(),):
            self._release()
            return
        self.execute(lambda: self._resume(result, error))

    def _release(self) -> None:
        steps, self._steps = self._steps, None
        self._request = None
        self._index_result = None
        QApplication.instance().removeEventFilter(self.input_gate)
        try:
            if steps is not None:
                steps.close()
        finally:
            self.finished.emit()

    def close(self) -> None:
        """Discard the pending result before the window tears down its renderers."""
        if self._worker is not None:
            self._worker.stop()
            self._worker.wait()
        if self.busy:
            self._release()
