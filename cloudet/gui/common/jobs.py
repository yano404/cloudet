"""Let a window ask background computations to stop during shutdown."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto

from PySide6.QtCore import Signal

from .workers import ComputeWorker

__all__ = ["Job", "JobAccess", "JobContext", "JobName", "JobPurpose"]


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
    MERGE_PREVIEW = auto()
    FACE_MAP = auto()
    FACE_REGION = auto()


class JobAccess(Enum):
    """Whether the computation must run in order with other project record access."""

    INDEPENDENT = auto()
    PROJECT_RECORDS = auto()


@dataclass(frozen=True)
class JobContext:
    """Cancellation and progress available to every background calculation."""

    cancelled: Callable[[], bool]
    report_progress: Callable[[int, int], None]


class Job(ComputeWorker):
    """Run cancellable work and relay counts from work that reports progress."""

    progress = Signal(int, int)

    def __init__(self, fn, parent=None):
        self.cancel = False
        super().__init__(lambda: fn(JobContext(lambda: self.cancel, self.progress.emit)), parent)

    def stop(self) -> None:
        self.cancel = True
