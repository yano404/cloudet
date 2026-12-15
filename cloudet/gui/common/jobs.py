"""Let a window ask background computations to stop during shutdown."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto

from PySide6.QtCore import Signal

from .work_activity import ProgressLabels
from .workers import ComputeWorker

__all__ = ["Job", "JobAccess", "JobContext", "JobName", "JobOptions", "JobPurpose", "RequestOptions"]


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
class RequestOptions:
    """Set the ordering, delivery and activity reporting for a request lane."""

    access: JobAccess = JobAccess.INDEPENDENT
    current: Callable | None = None
    began: Callable | None = None
    discarded: Callable | None = None
    remember: Callable | None = None
    finished: Callable | None = None
    report_as: str | None = None
    label: Callable | None = None
    retained: Callable | None = None
    progress_labels: Callable | None = None


@dataclass(frozen=True)
class JobOptions:
    """Describe a named job's inputs, result delivery and activity display."""

    inputs: object = None
    on_finished: Callable | None = None
    on_error: Callable | None = None
    error_label: str | None = None
    error_feedback: Callable | None = None
    reject_if_running: bool = False
    versions: Callable | None = None
    current: Callable | None = None
    on_outdated: Callable | None = None
    reuse: bool = False
    progress_labels: ProgressLabels | None = None
    activity_title: str | None = None


@dataclass(frozen=True)
class JobContext:
    """Cancellation and progress available to every background calculation."""

    cancelled: Callable[[], bool]
    report_progress: Callable[[int, int], None]
    retiring: Callable[[], bool]


class Job(ComputeWorker):
    """Run cancellable work and relay counts from work that reports progress."""

    progress = Signal(int, int)

    def __init__(self, fn, parent, *, retiring):
        self.cancel = False
        super().__init__(lambda: fn(JobContext(lambda: self.cancel, self.progress.emit, retiring)), parent)

    def stop(self) -> None:
        """Request cancellation the next time the computation checks its context."""
        self.cancel = True
