"""Base class of the window's background threads.

A QThread destroyed while it runs aborts the process, so the window, when it
closes, asks every worker to stop and then waits for it. Workers are created
with the window as parent (so ``findChildren(Worker)`` finds them) and say
how to stop (``stop``); tests/test_window_state.py checks both.
"""

from __future__ import annotations

from PySide6.QtCore import QThread


class Worker(QThread):
    def stop(self) -> None:
        """Ask the work to end soon (a no-op for work that cannot be stopped)."""
        raise NotImplementedError(f"{type(self).__name__} must say how it stops")


class ComputeWorker(Worker):
    """Run one computation (``fn()``, no Qt in it) off the UI thread; keeps its result or exception."""

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn
        self.result = None
        self.error: BaseException | None = None

    def stop(self) -> None:
        """A computation is one call and cannot be stopped; the window waits for it."""

    def run(self) -> None:
        try:
            self.result = self._fn()
        except BaseException as e:  # re-raised on the UI thread by the caller
            self.error = e


def run_steps(steps, compute):
    """Drive sequential work synchronously for a caller that owns its dispatcher."""
    try:
        task = next(steps)
        while True:
            try:
                result = compute(task)
            except Exception as error:
                task = steps.throw(error)
            else:
                task = steps.send(result)
    except StopIteration as done:
        return done.value
