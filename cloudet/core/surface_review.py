"""Geometry, samples and labels for comparing sources on one surface."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReviewGrid:
    """Occupied cells of a surface in local coordinates."""

    bin_mm: float
    bins_i: np.ndarray
    bins_j: np.ndarray


@dataclass(frozen=True)
class ReviewFrame:
    """Surface coordinates and a mapping back to the displayed world frame."""

    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    seed: np.ndarray
    to_world: Callable[[float, float], np.ndarray]

    def section_origin(self):
        """Project the initial crosshair onto the in-plane axes."""
        offset = np.asarray(self.seed, dtype=np.float64) - self.origin
        return float(offset @ self.u), float(offset @ self.v)


@dataclass(frozen=True)
class ReviewSeries:
    """One source's samples, cell coverage and values, all in millimetres."""

    key: str
    uvh_mm: np.ndarray
    covered: np.ndarray
    height_mm: np.ndarray
    comparison_mm: np.ndarray
    point_kind: str = "points"


@dataclass(frozen=True)
class ReviewLegendEntry:
    """A selectable source and its short comparison with details."""

    key: str
    short: str
    detail: str
    warn: bool = False
    pairs: str = ""
    label: str = ""


@dataclass(frozen=True)
class ReviewLegend:
    """Comparison description, source rows and notices about unavailable sources."""

    title: str
    detail: str
    entries: tuple[ReviewLegendEntry, ...]
    notices: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass(frozen=True)
class ReviewLabels:
    """Words for the reference, map controls and positive height direction."""

    reference_height: str
    positive_direction: str = "nearer"
    coverage: str = "scans"
    map_hint: str = "Where the scans are, or the gap between the scans in each bin."
    comparison: str = "d"
    units: str = "µm"


@dataclass(frozen=True)
class SurfaceReview:
    """The complete plot input for one surface and one comparison."""

    frame: ReviewFrame
    grid: ReviewGrid
    series: tuple[ReviewSeries, ...]
    legend: ReviewLegend
    labels: ReviewLabels
