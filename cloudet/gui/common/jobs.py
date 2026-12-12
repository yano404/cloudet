"""Let a window ask background computations to stop during shutdown."""

from __future__ import annotations

from enum import Enum, auto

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
    """``fn(cancelled)``: ``cancelled()`` is True once :meth:`stop` was asked (a computation that cannot stop
    ignores it)."""

    def __init__(self, fn, parent=None):
        self.cancel = False
        super().__init__(lambda: fn(lambda: self.cancel), parent)

    def stop(self) -> None:
        self.cancel = True
