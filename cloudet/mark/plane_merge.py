"""Compare the fitted portions of planes proposed for merging in one scan."""

from itertools import combinations

from cloudet.core.block_plane_fit import MIN_SURFACE_POINTS
from cloudet.core.plane_opening import plane_opening


def merge_supports(planes):
    """Locate each supported fit's inlier vertices in the original scan."""
    supports = []
    for plane in planes:
        geometry = (plane.get("fit") or {}).get("plane") or {}
        inliers = geometry.get("inlier_local")
        if inliers is not None and len(inliers) >= MIN_SURFACE_POINTS:
            supports.append(plane["indices"][inliers])
    return tuple(supports)


def merge_opening(cloud, supports, threshold_mm):
    """Return the largest opening that warrants confirmation before merging."""
    points = [cloud[indices] for indices in supports]
    openings = (plane_opening(left, right) for left, right in combinations(points, 2))
    warnings = (opening for opening in openings if opening is not None and opening.lower_mm > threshold_mm)
    return max(warnings, key=lambda opening: opening.distance_mm, default=None)
