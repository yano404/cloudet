"""A computation of the new window off the UI thread that can be asked to stop (Check, Compute overlaps) — or
that is one call and is waited for (Pre-check, Adjust): closing the window asks every one to stop, then waits."""

from __future__ import annotations

from cloudet.ui.workers import ComputeWorker

__all__ = ["Job"]


class Job(ComputeWorker):
    """``fn(cancelled)``: ``cancelled()`` is True once :meth:`stop` was asked (a computation that cannot stop
    ignores it)."""

    def __init__(self, fn, parent=None):
        self.cancel = False
        super().__init__(lambda: fn(lambda: self.cancel), parent)

    def stop(self) -> None:
        self.cancel = True
