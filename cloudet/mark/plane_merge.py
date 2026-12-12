"""Compare the supported portions of planes selected for merging."""

from dataclasses import dataclass
from itertools import combinations

from cloudet.core.block_plane_fit import MIN_SURFACE_POINTS
from cloudet.core.plane_opening import opening_between, opening_surface


@dataclass(frozen=True)
class MergeOpenings:
    """The estimated openings over each pair's observed surface."""

    measurements: tuple = ()

    @property
    def maximum(self):
        """The largest measured opening in the selection."""
        return max(self.measurements, key=lambda opening: opening.distance_mm, default=None)

    def above(self, threshold_mm):
        """The largest opening that exceeds the threshold after allowing for uncertainty."""
        exceeding = (opening for opening in self.measurements if opening.lower_mm > threshold_mm)
        return max(exceeding, key=lambda opening: opening.distance_mm, default=None)


def merge_supports(planes):
    """Locate each supported fit's inlier vertices in the original scan."""
    supports = []
    for plane in planes:
        geometry = (plane.get("fit") or {}).get("plane") or {}
        inliers = geometry.get("inlier_local")
        if inliers is not None and len(inliers) >= MIN_SURFACE_POINTS:
            supports.append(plane["indices"][inliers])
    return tuple(supports)


def measure_openings(cloud, supports, cancelled=lambda: False):
    """Measure each pair over its own observed points using the shared opening."""
    surfaces = []
    for indices in supports:
        if cancelled():
            return None
        if surface := opening_surface(cloud[indices]):
            surfaces.append(surface)
    measurements = []
    for left, right in combinations(surfaces, 2):
        if cancelled():
            return None
        opening = opening_between(left, right)
        if opening is not None:
            measurements.append(opening)
    return MergeOpenings(tuple(measurements))
