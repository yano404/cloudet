"""Let a window ask background computations to stop during shutdown."""

from __future__ import annotations

from .workers import ComputeWorker

__all__ = ["Job"]


class Job(ComputeWorker):
    """``fn(cancelled)``: ``cancelled()`` is True once :meth:`stop` was asked (a computation that cannot stop
    ignores it)."""

    def __init__(self, fn, parent=None):
        self.cancel = False
        super().__init__(lambda: fn(lambda: self.cancel), parent)

    def stop(self) -> None:
        self.cancel = True
