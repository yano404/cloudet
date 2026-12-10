"""Measure point visibility around the marker rim and the supporting face."""

from dataclasses import dataclass

import numpy as np

from cloudet.core.circular_feature import FaceCloud, FeatureFrame, fit_ring_plane


SECTOR_COUNT = 24
RADIAL_CELLS = 4


@dataclass(frozen=True)
class MarkerLocation:
    """The measured marker centre and rim in the residual map axes."""

    index: int
    u: float
    v: float
    radius: float
    up: tuple | None


def direction_counts(distance, angle, inner, outer):
    """The fit's occupancy grid, reduced to the occupied radii in each direction."""
    keep = (distance >= inner) & (distance < outer)
    sectors = np.floor((angle[keep] + np.pi) / (2 * np.pi / SECTOR_COUNT)).astype(np.int64) % SECTOR_COUNT
    radii = np.clip(((distance[keep] - inner) / (outer - inner) * RADIAL_CELLS).astype(np.int64), 0, RADIAL_CELLS - 1)
    cells = np.bincount(sectors * RADIAL_CELLS + radii, minlength=SECTOR_COUNT * RADIAL_CELLS)
    return tuple(map(int, np.count_nonzero(cells.reshape(SECTOR_COUNT, RADIAL_CELLS), axis=1)))


def _marker_view(cloud, marker, params):
    radius = marker.radius
    center = np.array([marker.u, marker.v])
    ring_inner = params.ring_inner_ratio * radius
    ring_outer = params.ring_outer_ratio * radius
    points = cloud.near(center, ring_outer)
    u, v = (points[:, :2] - center).T
    distance = np.hypot(u, v)
    angle = np.arctan2(v, u)
    ring = direction_counts(distance, angle, ring_inner, ring_outer)
    datum = fit_ring_plane(points, center, ring_inner, ring_outer)
    if datum is None:
        return (0,) * SECTOR_COUNT, ring

    a, b, c = datum[0]
    height = points[:, 2] - (a * points[:, 0] + b * points[:, 1] + c)
    inner = params.band_inner_ratio * radius
    threshold = params.height_mm
    if marker.up is not None:
        side = 1 if np.dot(marker.up, cloud.frame.normal) >= 0 else -1
        feature = side * np.sign(threshold if threshold else 1) * height > abs(threshold)
        return direction_counts(distance[feature], angle[feature], inner, radius), ring

    # Older rim fits may lack a signed feature normal. Compare both face sides.
    positive = height > abs(threshold)
    negative = height < -abs(threshold)
    counts = [direction_counts(distance[mask], angle[mask], inner, radius) for mask in (positive, negative)]
    return max(counts, key=sum), ring


def measure_marker_views(points, indices, frame: FeatureFrame, params, markers, cancelled):
    """Measure the occupancy of every marker until the display request is cancelled."""
    if cancelled():
        return {}
    cloud = FaceCloud(points[indices], frame, params.slab_mm)
    result = {}
    for marker in markers:
        if cancelled():
            break
        result[marker.index] = _marker_view(cloud, marker, params)
    return result
