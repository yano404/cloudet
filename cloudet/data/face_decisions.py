"""The operator's choices about an object face, independent of the adjustment."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cloudet.data.object_faces import Source


@dataclass(frozen=True)
class FaceExclusion:
    """The reason and measured value for a rejected scan or region."""

    reason: str
    difference_mm: float | None = None
    probability: float | None = None


@dataclass(frozen=True)
class FaceApproval:
    """Acceptance of a face's original vertices in one adjustment."""

    adjustment: str
    point_digest: str


@dataclass(frozen=True)
class FaceDecisions:
    """The explicit exclusions, retained scope and inspection of a face."""

    excluded_scans: dict[str, FaceExclusion] = field(default_factory=dict)
    excluded_regions: tuple[tuple["Source", FaceExclusion], ...] = ()
    scope: tuple["Source", ...] | None = None
    scope_photo: tuple[str, ...] = ()
    approved: FaceApproval | None = None
    split_from: str | None = None
    excluded_marks: tuple[tuple[str, int], ...] = ()

    def affects_fit(self):
        """Whether these choices can change which vertices enter the fit."""
        return bool(self.excluded_scans or self.excluded_regions or self.scope is not None or self.excluded_marks)
