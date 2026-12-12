"""Let a window ask background computations to stop during shutdown."""

from __future__ import annotations

from enum import Enum, auto

from PySide6.QtCore import Signal

from .workers import ComputeWorker

__all__ = ["Job", "JobName", "JobPurpose"]


class JobName(str, Enum):
    """Name a command that owns one background request lane."""

    ADJUST = "adjust"
    PRECHECK = "precheck"
    CHECK = "check"
    COMPARE = "compare"
    COMPUTE_OVERLAPS = "overlaps"
    REVIEW = "review"
    OVERLAP_FACES = "overlap faces"
    OVERLAP_RESIDUALS = "overlap residuals"
    REGISTER_SETTINGS = "Register settings effects"


class JobPurpose(Enum):
    """Describe what a finished computation supplies to the window."""

    REQUEST = auto()
    OPERATION_STEP = auto()
    PICK_INDEX = auto()
    DISPLAY_POINTS = auto()
    MARKER_VIEWS = auto()
    FACE_MAP = auto()
    FACE_REGION = auto()


class Job(ComputeWorker):
    """Run cancellable work and relay counts from work that reports progress."""

    progress = Signal(int, int)

    def __init__(self, fn, parent=None, *, reports_progress=False):
        self.cancel = False
        super().__init__(lambda: self._calculate(fn, reports_progress), parent)

    def _calculate(self, fn, reports_progress):
        def cancelled():
            return self.cancel

        if reports_progress:
            return fn(cancelled, self.progress.emit)
        return fn(cancelled)

    def stop(self) -> None:
        self.cancel = True
