"""Fit a plane or a sticker rim on the points selected by the residual map."""

from dataclasses import dataclass

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.circle import rim_fit_finish, rim_fit_from_seed, robust_fit_circle
from cloudet.core.constants import FIT_MAX_THRESHOLD_MM
from cloudet.core.mainplane import MainPlaneParams, extract_main_plane
from cloudet.core.multiplane import bimodality_flag
from cloudet.data.schema import plane_from_json, plane_to_json
from cloudet.mark.stickers import rim_circle_entry


class RegionFitRefusal(CalculationRefused):
    """The selected points do not give the requested fitted entity."""


@dataclass(frozen=True)
class MapMarkerFit:
    """A fitted circle, its contribution to the group, and quality information."""

    result: object
    entry: dict
    n_points: int
    note: str
    warnings: tuple[str, ...] = ()


CLICK_MOVE_WARNING_MM = 3.0
MIN_REGION_PLANE_POINTS = 50
MIN_REGION_MARKER_POINTS = 20
MAX_REGION_COMPONENT_POINTS = 1_000
REGION_RANSAC_TRIALS = 800


def fit_region_plane(points, indices, support, next_index, settings):
    """Fit connected points in the selected region and retain the indices of its inliers."""
    subset = points[indices]
    selected_count = len(indices)
    minimum = min(MAX_REGION_COMPONENT_POINTS, max(MIN_REGION_PLANE_POINTS, selected_count // 5))
    result = extract_main_plane(
        subset,
        MainPlaneParams(ransac_backend=settings.ransac_backend, max_threshold_mm=FIT_MAX_THRESHOLD_MM,
                        min_points=minimum, compute_backend=settings.compute_backend),
        clicked=None,
        coarse_plane=plane_from_json(support).as_array(),
    )
    if result.n_main < MIN_REGION_PLANE_POINTS:
        raise RegionFitRefusal("refit produced too few main-component points")
    mad = float(result.fit.stats_inliers["mad_sigma"])
    bimodal = bool(bimodality_flag(result.plane.signed_distances(subset[result.main_mask]), mad))
    return {
        "plane_index": next_index,
        "compute_backend": settings.compute_backend,
        **plane_to_json(result.plane),
        "n_points": int(result.n_main),
        "status": result.status,
        "reasons": list(result.reasons) + ["selection_refit"],
        "bimodal": bimodal,
        "mad_sigma_mm": mad,
        "threshold_mm": float(result.fit.threshold),
        "source_plane_index": int(support["plane_index"]),
        "n_selected": selected_count,
        "inlier_local": np.asarray(indices, dtype=np.int64)[result.main_mask],
    }


def fit_region_marker(points, local, group_indices, support, diameter, features):
    """Fit a rim from the selected points and refine it on a narrow band."""
    plane = plane_from_json(support)
    result = robust_fit_circle(
        points[local], threshold=FIT_MAX_THRESHOLD_MM, seed=0, plane=plane,
        diameter_mm=diameter, diameter_fixed=True, ransac_iterations=REGION_RANSAC_TRIALS,
    )
    try:
        result, band, _ = rim_fit_finish(
            points, plane, diameter, np.asarray(result.circle.center), threshold=FIT_MAX_THRESHOLD_MM,
        )
    except ValueError as error:
        raise RegionFitRefusal(f"no rim around the selection's circle: {error}") from error
    entry = rim_circle_entry(
        result, points, band, plane_index=int(support.get("plane_index", 0)), how="uv_selection",
        group_indices=group_indices, features=features, warnings=(),
    )
    return MapMarkerFit(result, entry, len(band), "marker on selection")


def precise_circle_near(circles, support, xyz, radius):
    """Return a rim-fit marker on this plane within the in-plane distance."""
    plane = plane_from_json(support)
    for circle in circles:
        if int(circle.get("support_plane_index", -1)) != int(support.get("plane_index", 0)):
            continue
        if "circular_feature" not in (circle.get("reasons") or []):
            continue
        offset = np.asarray(circle["center"], dtype=np.float64) - xyz
        if float(np.linalg.norm(np.cross(offset, plane.normal))) <= radius:
            return str(circle.get("name") or f"cir{circle.get('circle_index', 0)}")
    return None


def fit_clicked_marker(points, local, group_indices, support, click, diameter, features):
    """Fit on rings recentered from the click and report a distant solution."""
    plane = plane_from_json(support)
    try:
        result, inliers = rim_fit_from_seed(points[local], plane, diameter, click, threshold=FIT_MAX_THRESHOLD_MM)
    except ValueError as error:
        raise RegionFitRefusal(str(error)) from error
    center = np.asarray(result.circle.center, dtype=np.float64)
    moved = float(np.linalg.norm(np.cross(center - click, plane.normal)))
    warnings = (
        (f"centre {moved:.1f} mm from the click: check the circle (click nearer the centre)",)
        if moved > CLICK_MOVE_WARNING_MM else ()
    )
    indices = local[inliers]
    entry = rim_circle_entry(
        result, points, indices, plane_index=int(support.get("plane_index", 0)), how="rim_click",
        group_indices=group_indices, features=features, warnings=warnings,
    )
    return MapMarkerFit(result, entry, len(indices), f"marker from a click, moved {moved:.1f} mm", warnings)
