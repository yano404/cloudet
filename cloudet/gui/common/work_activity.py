"""Publish running and finished work independently of the selected workspace."""

from dataclasses import dataclass, replace
from time import monotonic

from PySide6.QtCore import QObject, Signal


@dataclass(frozen=True)
class WorkResult:
    """The title, elapsed time and any failure reported by a completed operation."""

    title: str
    seconds: float
    failure: str | None = None
    detail: str = ""


@dataclass(frozen=True)
class ProgressLabels:
    """Describe work before its count is known and what the count measures."""

    before_count: str
    count_unit: str
    after_count: str = ""


@dataclass(frozen=True)
class RunningWork:
    """Progress of one running operation, with a rate measured since counts began."""

    title: str
    started: float
    completed: int = 0
    total: int | None = None
    began_counting: float | None = None
    remaining_seconds: float | None = None
    progress_labels: ProgressLabels | None = None


class WorkActivity(QObject):
    """Track operations by their lifetime, even when names are repeated."""

    changed = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self._running = {}
        self.result = None

    @property
    def running(self):
        """Operations currently in progress, in start order."""
        return tuple(self._running.values())

    def title_for(self, token):
        """Return the label belonging to a particular running operation."""
        entry = self._running.get(token)
        return None if entry is None else entry.title

    def begin(self, title, *, progress_labels=None):
        """Start one operation and replace the previous completion notice."""
        token = object()
        self._running[token] = RunningWork(title, monotonic(), progress_labels=progress_labels)
        self.result = None
        self.changed.emit()
        return token

    def report(self, token, completed, total):
        """Publish the count and estimate the remaining time from completed work."""
        operation = self._running.get(token)
        if operation is None:
            return
        if not operation.completed <= completed <= total or (operation.total is not None and total != operation.total):
            return
        now = monotonic()
        began = operation.began_counting if operation.began_counting is not None else now
        remaining = (now - began) * (total - completed) / completed if completed else None
        self._running[token] = replace(operation, completed=completed, total=total,
                                       began_counting=began, remaining_seconds=remaining)
        self.changed.emit()

    def finish(self, token, *, cancelled=False, failure=None, detail=""):
        """End one operation and keep its outcome unless its result was discarded."""
        operation = self._running.pop(token, None)
        if operation is None:
            return
        if not cancelled and (failure is not None or self.result is None or self.result.failure is None):
            self.result = WorkResult(operation.title, monotonic() - operation.started, failure, detail)
        self.changed.emit()

    def clear(self):
        """Remove work belonging to a closing window."""
        self._running.clear()
        self.result = None
        self.changed.emit()


def computing_title(title, message):
    """Use the detail of an existing Review start message in the compact activity label."""
    heading = message.split(" …", 1)[0]
    if title == "Review" and heading.startswith("Reviewing face ") and heading.endswith(" (alone)"):
        return "ICP only"
    return title
