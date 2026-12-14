"""Planar circle fitting (project to plane UV, then 2D RANSAC / LSQ).

Circle model: center ``c``, plane unit normal ``n``, diameter ``Φ`` (mm).
Residual is the distance in the plane from ``c`` to the projected point,
minus ``Φ/2`` (plus a small out-of-plane penalty when scoring 3D points).

When a supporting ``plane`` is given (UV / Groups face), it is **locked**:
only the in-plane center (and free diameter) are estimated, so the center
lies on that face by construction. If omitted, a plane is estimated once
from the points and then locked the same way.

API / JSON use **diameter_mm**. With ``diameter_fixed``, only the center
is estimated on the locked plane.
"""

from __future__ import annotations


from cloudet.core.plane import Plane
from cloudet.core.plane_geometry import plane_uv_basis

__all__ = [
    "Circle",
    "CircleFitResult",
    "fit_circle_2d_lsq",
    "marker_circle_stats",
    "marker_dot",
    "scan_line_coverage",
    "ransac_circle",
    "robust_fit_circle",
    "rim_fit_from_seed",
    "sticker_height",
]


# Annulus half-widths (mm) of rim_fit_from_seed, widest first: each fit
# re-centres the next, narrower annulus.
# Half-width (mm, about the radius) of the band every rim fit is finished on
# (rim_fit_finish): one definition of a rim centre however the fit started.


# Where a sticker's marker point is measured (marker_dot): the face ring
# around it (× R) and the radius of its silver dot.


from cloudet.core.circle_features import (
    marker_dot,
    rim_fit_finish,
    rim_fit_from_seed,
    scan_line_coverage,
)
from cloudet.core.circle_refinement import (
    Circle,
    CircleFitResult,
    fit_circle_2d_lsq,
    marker_circle_stats,
    ransac_circle,
    robust_fit_circle,
    sticker_height,
)
