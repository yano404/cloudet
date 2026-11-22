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
