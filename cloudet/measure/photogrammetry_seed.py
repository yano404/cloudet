"""Seed a scan surface from the bounded plane of its photogrammetry points."""

from dataclasses import dataclass
from math import cos

import numpy as np
from scipy.spatial import ConvexHull

from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.register.face_collection import FaceSeed


MIN_PHOTO_POINTS = 3  # A plane and its initial extent need three distinct points.
MIN_IN_PLANE_RATIO = 0.05  # Reject an almost straight line within the seed plane.
MIN_ACQUIRED_POINTS = 500  # Minimum original vertices accepted from each scan.
HULL_EPSILON_MM = 1e-8  # Allow roundoff for points on the polygon's boundary.


@dataclass(frozen=True, eq=False)
class PhotogrammetrySeed:
    """A plane with a convex footprint, in the adjustment's axes."""

    points: np.ndarray
    centre: np.ndarray
    axes: np.ndarray
    normal: np.ndarray
    boundary: np.ndarray

    def candidate(self, scan, points, band_mm):
        """Find the scan vertex closest to the target centre inside the footprint."""
        relative = points - self.centre
        heights = relative @ self.normal
        slab = np.flatnonzero(np.abs(heights) <= band_mm)
        local = relative[slab] @ self.axes.T
        inside = np.all(local @ self.boundary[:, :2].T + self.boundary[:, 2] <= HULL_EPSILON_MM, axis=1)
        candidates = slab[inside]
        if not len(candidates):
            return None
        nearest = candidates[np.argmin(np.linalg.norm(relative[candidates], axis=1))]
        return FaceSeed(scan, points[nearest], -self.normal, self.axes[1])

    def bounds(self, band_mm):
        """Bound the footprint at both ends of the scan search band."""
        margin = np.abs(self.normal) * band_mm
        projected = self.centre + ((self.points - self.centre) @ self.axes.T) @ self.axes
        return projected.min(axis=0) - margin, projected.max(axis=0) + margin

    def agrees(self, face, distance_mm, angle_mrad):
        """Keep grown regions on the plane defined by the photo points."""
        return (abs((self.centre - face.origin) @ face.n) <= distance_mm
                and abs(self.normal @ face.n) >= cos(angle_mrad * 1e-3))


def photogrammetry_seed(points, *, centre=None):
    """Construct a seed whose extent and planarity can be checked before a scan read."""
    if not len(points):
        raise InvalidMeasurement("no photogrammetry points")
    if len(points) < MIN_PHOTO_POINTS:
        raise InvalidMeasurement("fewer than 3 points")
    points = np.asarray(points, dtype=float)
    mean = points.mean(axis=0)
    _, singular, directions = np.linalg.svd(points - mean, full_matrices=False)
    if singular[0] == 0 or singular[1] < MIN_IN_PLANE_RATIO * singular[0]:
        raise InvalidMeasurement("points in a line")
    origin = mean if centre is None else np.asarray(centre, dtype=float)
    boundary = ConvexHull((points - origin) @ directions[:2].T).equations
    return PhotogrammetrySeed(points, origin, directions[:2], directions[-1], boundary)
