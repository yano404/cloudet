"""Geometry, samples and labels for comparing sources on one surface."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from cloudet.core.constants import MAX_SURFACE_MAP_BINS
from cloudet.core.voxel_index import floor_surface_coordinates, group_surface_bins, surface_bin_coordinates


@dataclass(frozen=True)
class ReviewGrid:
    """Occupied cells of a surface in local coordinates."""

    bin_mm: float
    bins_i: np.ndarray
    bins_j: np.ndarray

    @classmethod
    def containing(cls, uv, bin_mm):
        """Increase cell width only if a dense image would exceed its axis limit."""
        if not len(uv):
            return cls(bin_mm, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        first, last = floor_surface_coordinates(np.stack((uv.min(axis=0), uv.max(axis=0))), bin_mm)
        if np.any(last - first + 1 > MAX_SURFACE_MAP_BINS):
            # Leave a cell at each end for the alignment of the grid to zero.
            bin_mm = float(np.ptp(uv, axis=0).max() / (MAX_SURFACE_MAP_BINS - 2))
        cells, _ = group_surface_bins(surface_bin_coordinates(uv, bin_mm))
        return cls(bin_mm, cells[:, 0], cells[:, 1])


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
