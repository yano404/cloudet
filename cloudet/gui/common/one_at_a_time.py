"""Run background jobs that cannot be stopped one at a time (Qt-free).

A spatial index build is one ``VoxelHashGrid(...)`` call: once started it
runs to the end, cancelled or not. Starting a new build whenever the old one
is cancelled piles up parallel builds (e.g. when scans are switched quickly).
:class:`OneAtATime` keeps at most one job running:

- :meth:`request` makes a job the wanted one and starts it when nothing runs;
  otherwise it waits (only the latest request waits);
- :meth:`cancel` forgets the wanted job; the running one finishes and its
  result is dropped;
- :meth:`done` is called when the running job ends (with a result or an
  error). It says whether the result is still wanted, and starts the waiting
  job if there is one.

Jobs are compared with ``==``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

__all__ = ["OneAtATime"]


class OneAtATime:
    def __init__(self, start: Callable[[Any], None]):
        self._start_fn = start
        self.running: Any = None
        self.wanted: Any = None

    def request(self, job) -> None:
        if self._start_fn is None:
            return
        self.wanted = job
        if self.running is None:
            self._start(job)

    def cancel(self) -> None:
        self.wanted = None

    def close(self) -> None:
        """Forget both requests after the owner has stopped deliveries."""
        self.running = self.wanted = self._start_fn = None

    def done(self, job) -> bool:
        """The running ``job`` ended. Returns whether its result is still wanted."""
        if job != self.running:
            raise ValueError(f"{job!r} is not the running job ({self.running!r})")
        self.running = None
        if self.wanted is not None and self.wanted == job:
            self.wanted = None
            return True
        if self.wanted is not None:
            self._start(self.wanted)
        return False

    def _start(self, job) -> None:
        self.running = job
        try:
            self._start_fn(job)
        except BaseException:
            self.running = None  # nothing runs; a later request may try again
            raise
