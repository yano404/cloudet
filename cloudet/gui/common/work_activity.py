"""Publish running and finished work independently of the selected workspace."""

from dataclasses import dataclass
from time import monotonic

from PySide6.QtCore import QObject, Signal


@dataclass(frozen=True)
class WorkResult:
    """The title, elapsed time and any failure reported by a completed operation."""

    title: str
    seconds: float
    failure: str | None = None
    detail: str = ""


class WorkActivity(QObject):
    """Track operations by their lifetime, even when names are repeated."""

    changed = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self._running = {}
        self.result = None

    @property
    def running(self):
        """Titles of the work currently in progress, in start order."""
        return tuple(title for title, _ in self._running.values())

    def title_for(self, token):
        """Return the label belonging to a particular running operation."""
        entry = self._running.get(token)
        return None if entry is None else entry[0]

    def begin(self, title):
        """Start one operation and replace the previous completion notice."""
        token = object()
        self._running[token] = title, monotonic()
        self.result = None
        self.changed.emit()
        return token

    def finish(self, token, *, cancelled=False, failure=None, detail=""):
        """End one operation and keep its outcome unless its result was discarded."""
        operation = self._running.pop(token, None)
        if operation is None:
            return
        if not cancelled and (failure is not None or self.result is None or self.result.failure is None):
            title, started = operation
            self.result = WorkResult(title, monotonic() - started, failure, detail)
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
