"""Circle features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from cloudet.core.plane import Plane
from cloudet.core.plane_geometry import mad_sigma_about, plane_uv_basis, project_plane_coordinates
from cloudet.core.circle_refinement import (
    Circle,
    CircleFitResult,
    RIM_FINISH_BAND_MM,
    RIM_SEED_BANDS_MM,
    robust_fit_circle,
)


RIM_SEED_MIN_POINTS = 20
RIM_FINISH_MIN_POINTS = 20


def _rim_band_mask(points, centre, normal, radius, band, min_points):
    """Select points within the radial band and require enough points to fit."""
    distances = np.linalg.norm(np.cross(points - centre, normal), axis=1)
    selected = np.abs(distances - radius) <= float(band)
    count = np.count_nonzero(selected)
    if count < min_points:
        raise ValueError(f"too few points ({count}) within {band:g} mm of the rim")
    return selected


def rim_fit_from_seed(
    points: np.ndarray,
    plane: Plane,
    diameter_mm: float,
    seed_center: np.ndarray,
    *,
    threshold: float,
    bands_mm: tuple[float, ...] = RIM_SEED_BANDS_MM,
    ransac_iterations: int = 800,
    seed: int = 0,
) -> tuple[CircleFitResult, np.ndarray]:
    """Rim fit of a circle of known diameter starting near ``seed_center``.

    The same fit as on a hand-selected rim band (:func:`robust_fit_circle`
    on a locked ``plane``, fixed diameter), on the points whose in-plane
    distance from the current centre is within ``band`` of the radius; each
    band re-centres the next. On real stickers it reproduces hand rim fits
    when the seed is within ~2 mm of the centre; farther seeds may end on a
    different circle, so callers report how far the centre moved.

    Returns ``(result, selected)`` (``selected``: indices into ``points`` of
    the last band; ``result.inlier_mask`` is over them); raises ValueError
    (why) when a band holds fewer than 20 points or the finish does not
    settle.
    """
    coordinates = np.asarray(points, dtype=np.float64)
    normal = np.asarray(plane.normal, dtype=np.float64)
    radius = 0.5 * float(diameter_mm)
    centre = np.asarray(seed_center, dtype=np.float64).reshape(3)
    centre = plane.project_point(centre)
    for band in bands_mm:
        selected = np.flatnonzero(_rim_band_mask(coordinates, centre, normal, radius, band, RIM_SEED_MIN_POINTS))
        fit = robust_fit_circle(
            coordinates[selected], threshold=threshold, seed=seed, plane=plane,
            diameter_mm=diameter_mm, diameter_fixed=True, ransac_iterations=ransac_iterations,
        )
        centre = np.asarray(fit.circle.center, dtype=np.float64)
    fit, selected, _rounds = rim_fit_finish(coordinates, plane, diameter_mm, centre, threshold=threshold)
    return fit, selected


RIM_SEARCH_TRAVEL_MM = 1.0  # Reuse the local point set as the fitted centre settles.
RIM_SEARCH_ROUNDING = 32 * np.finfo(np.float64).eps  # Allow for centring and projection in the broad search.


class _RimNeighborhood:
    """Keep a conservative subset for repeated thin-band tests on the same plane."""

    def __init__(self, points, normal, radius):
        self.points = points
        self.normal = normal
        self.radius = radius
        self.axes = np.column_stack(plane_uv_basis(normal))
        self.anchor = None
        self.rows = None
        self.nearby = None

    def band(self, center, radius, width):
        if self.anchor is None or np.linalg.norm((center - self.anchor) @ self.axes) > RIM_SEARCH_TRAVEL_MM:
            self._read(center)
        selected = _rim_band_mask(self.nearby, center, self.normal, radius, width, RIM_FINISH_MIN_POINTS)
        return self.rows[selected]

    def _read(self, center):
        self.anchor = center
        if not len(self.points):
            self.rows = np.empty(0, dtype=np.intp)
            self.nearby = self.points
            return
        extent = np.maximum(np.abs(self.points.min(axis=0)), np.abs(self.points.max(axis=0)))
        padding = RIM_SEARCH_TRAVEL_MM + RIM_SEARCH_ROUNDING * max(1.0, float(extent.max()), np.abs(center).max())
        projected = (self.points - center) @ self.axes
        self.rows = np.flatnonzero((np.abs(projected) <= self.radius + padding).all(axis=1))
        self.nearby = self.points[self.rows]


def rim_fit_finish(
    points: np.ndarray,
    plane: Plane,
    diameter_mm: float,
    center: np.ndarray,
    *,
    threshold: float,
    band_mm: float = RIM_FINISH_BAND_MM,
    max_rounds: int = 20,
    tol_mm: float = 1e-4,
) -> tuple[CircleFitResult, np.ndarray, int]:
    """The finish of every rim fit: the circle of known diameter on the
    locked ``plane`` fitted to the points within ``band_mm`` of the radius
    about the current centre, re-centred until it moves less than
    ``tol_mm``. Started near the centre (Detect's, a hand selection's fit,
    the click bands') it gives one centre for one sticker; a narrow band also
    cannot slide across a dense flat face the way a wide one can.

    Deterministic refinement avoids jumping between consensus sets when
    a few points enter or leave the band.

    Returns ``(result, selected, rounds)``; raises ValueError when the band
    holds fewer than 20 points or the centre has not settled after
    ``max_rounds``.
    """
    coordinates = np.asarray(points, dtype=np.float64)
    normal = np.asarray(plane.normal, dtype=np.float64)
    radius = 0.5 * float(diameter_mm)
    centre = np.asarray(center, dtype=np.float64).reshape(3)
    centre = plane.project_point(centre)
    centre_travel = float("inf")
    neighborhood = _RimNeighborhood(coordinates, normal, radius + float(band_mm))
    for rounds in range(1, max_rounds + 1):
        selected = neighborhood.band(centre, radius, band_mm)
        fit = robust_fit_circle(
            coordinates[selected], threshold=threshold, plane=plane, diameter_mm=diameter_mm, diameter_fixed=True,
            init=Circle(centre, normal, float(diameter_mm), True),
        )
        fitted_centre = np.asarray(fit.circle.center, dtype=np.float64)
        centre_travel = float(np.linalg.norm(np.cross(fitted_centre - centre, normal)))
        centre = fitted_centre
        if centre_travel < tol_mm:
            return fit, selected, rounds
    raise ValueError(f"the centre has not settled after {max_rounds} rounds (last move {centre_travel * 1e3:.1f} um)")


FACE_RING = (1.3, 2.1)


DOT_RADIUS_MM = 3.0


def _fit_plane(points: np.ndarray, start_normal: np.ndarray, *, iterations: int = 5) -> tuple[np.ndarray, float, np.ndarray]:
    """Plane ``n · x = d`` through ``p`` with outliers beyond 3 MAD dropped.

    Starts from the median height along ``start_normal`` (robust to up to
    about half of the points off the face, e.g. a step through part of the
    ring), then refits least squares on the kept points; returns
    ``(n, d, kept mask)``.
    """

    def kept(residuals):
        median = float(np.median(residuals))
        mad = mad_sigma_about(residuals, median)
        return np.abs(residuals - median) <= max(3.0 * mad, 1e-6)

    keep = kept(points @ start_normal)
    if keep.sum() < 3:
        keep = np.ones(len(points), dtype=bool)
    for _ in range(iterations):
        centre = points[keep].mean(axis=0)
        normal = np.linalg.svd(points[keep] - centre, full_matrices=False)[2][-1]
        fitted_mask = kept((points - centre) @ normal)
        if fitted_mask.sum() < 3 or np.array_equal(fitted_mask, keep):
            break
        keep = fitted_mask
    centre = points[keep].mean(axis=0)
    normal = np.linalg.svd(points[keep] - centre, full_matrices=False)[2][-1]
    return normal, float(normal @ centre), keep


@dataclass(frozen=True)
class MarkerDotOptions:
    """Set the marker's surrounding ring, dot sampling and bootstrap settings."""

    ring: tuple[float, float] = FACE_RING
    dot_radius_mm: float = DOT_RADIUS_MM
    slab_mm: float = 2.0
    min_ring: int = 20
    min_dot: int = 5
    n_bootstrap: int = 200
    seed: int = 0


def marker_dot(
    points: np.ndarray,
    circle: Circle,
    *,
    up: np.ndarray,
    ring: tuple[float, float] = MarkerDotOptions.ring,
    dot_radius_mm: float = MarkerDotOptions.dot_radius_mm,
    slab_mm: float = MarkerDotOptions.slab_mm,
    min_ring: int = MarkerDotOptions.min_ring,
    min_dot: int = MarkerDotOptions.min_dot,
    n_bootstrap: int = MarkerDotOptions.n_bootstrap,
    seed: int = MarkerDotOptions.seed,
    options: MarkerDotOptions | None = None,
) -> dict:
    """Measure the silver dot relative to a plane fitted to its surrounding ring.

    The local face can tilt relative to the group's plane. The marker point
    is ``face_xyz + height_mm * normal``. Missing measurements retain their
    diagnostic reason and any ring or dot samples already counted.
    """
    if options is None:
        options = MarkerDotOptions(
            ring=ring,
            dot_radius_mm=dot_radius_mm,
            slab_mm=slab_mm,
            min_ring=min_ring,
            min_dot=min_dot,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    coordinates = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    report = {
        "face_xyz": None, "normal": None, "height_mm": None, "n_dot": 0, "height_sigma_mm": None,
        "n_ring": 0, "ring_rms_mm": None, "ring_coverage": 0.0, "ring_outlier_frac": None, "reason": None,
        "params": {"ring": [float(options.ring[0]), float(options.ring[1])], "dot_radius_mm": float(options.dot_radius_mm),
                   "slab_mm": float(options.slab_mm)},
    }
    fitted = _local_marker_face(coordinates, circle, up, options, report)
    if fitted is None:
        return report
    face, normal = fitted
    height = (coordinates - face) @ normal
    radial = np.linalg.norm((coordinates - face) - height[:, None] * normal, axis=1)
    dot_heights = height[(np.abs(height) <= options.slab_mm) & (radial < options.dot_radius_mm)]
    report["n_dot"] = int(len(dot_heights))
    if len(dot_heights) < options.min_dot:
        report["reason"] = "few_dot_points"
        return report
    report["height_mm"] = float(np.median(dot_heights))
    random = np.random.default_rng(int(options.seed))
    bootstrap_medians = np.median(
        dot_heights[random.integers(0, len(dot_heights), (int(options.n_bootstrap), len(dot_heights)))],
        axis=1,
    )
    report["height_sigma_mm"] = float(np.std(bootstrap_medians))
    return report


def _local_marker_face(points, circle, up, options, report):
    """Fit the ring and project the circle centre onto that local plane."""
    circle_normal = np.asarray(circle.normal, dtype=np.float64)
    circle_centre = np.asarray(circle.center, dtype=np.float64)
    radius = circle.radius_mm
    heights = (points - circle_centre) @ circle_normal
    near = points[np.abs(heights) <= options.slab_mm]
    u, v = plane_uv_basis(circle_normal)
    xy = project_plane_coordinates(near, circle_centre, u, v)
    radii = np.linalg.norm(xy, axis=1)
    in_ring = (radii >= options.ring[0] * radius) & (radii <= options.ring[1] * radius)
    report["n_ring"] = int(in_ring.sum())
    if report["n_ring"] < options.min_ring:
        report["reason"] = "few_ring_points"
        return None
    sectors = np.floor((np.arctan2(xy[in_ring, 1], xy[in_ring, 0]) + np.pi) / (2 * np.pi) * 12).astype(int) % 12
    report["ring_coverage"] = len(np.unique(sectors)) / 12.0
    normal, plane_offset, keep = _fit_plane(near[in_ring], circle_normal)
    if float(normal @ np.asarray(up, dtype=np.float64)) < 0:
        normal, plane_offset = -normal, -plane_offset
    if abs(float(normal @ circle_normal)) < 0.5:  # more than 60° off the circle: not the sticker's face
        report["reason"] = "face_tilted"
        return None
    residuals = near[in_ring][keep] @ normal - plane_offset
    report["ring_rms_mm"] = float(np.sqrt(np.mean(residuals**2)))
    report["ring_outlier_frac"] = float(1.0 - keep.mean())
    centre_offset = (plane_offset - float(normal @ circle_centre)) / float(normal @ circle_normal)
    face_point = circle_centre + centre_offset * circle_normal
    report["face_xyz"] = [float(x) for x in face_point]
    report["normal"] = [float(x) for x in normal]
    return face_point, normal


def scan_line_coverage(
    points: np.ndarray,
    order: np.ndarray,
    circle: Circle,
    *,
    radius_ratio: float = 1.5,
    slab_mm: float = 2.0,
    min_points: int = 50,
    min_run: int = 5,
    parallel_deg: float = 15.0,
) -> dict:
    """Measure step, spacing, and missing coverage of the dominant scan pass.

    The file order identifies contiguous samples along each scan line.
    """
    coordinates = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    vertex_order = np.asarray(order, dtype=np.int64).reshape(-1)
    radius = circle.radius_mm
    report = {"line_step_mm": None, "line_spacing_mm": None, "line_gap_mm": None, "line_direction": None,
              "n_lines": 0}
    u, v = plane_uv_basis(circle.normal)
    heights = (coordinates - circle.center) @ circle.normal
    xy = project_plane_coordinates(coordinates, circle.center, u, v)
    near_circle = (np.abs(heights) <= slab_mm) & (np.linalg.norm(xy, axis=1) < radius_ratio * radius)
    if near_circle.sum() < min_points:
        return report
    selected_vertices = vertex_order[near_circle]
    acquisition_order = np.argsort(selected_vertices, kind="stable")
    samples = xy[near_circle][acquisition_order]
    runs, median_step = _scan_line_runs(samples, selected_vertices[acquisition_order], min_run)
    if not runs:
        return report
    direction, in_main_pass = _main_scan_pass(runs, parallel_deg)
    across = np.array([-direction[1], direction[0]])
    positions = np.sort([float(np.median(run @ across)) for run, in_main in zip(runs, in_main_pass) if in_main])
    gaps = np.diff(positions)
    gaps = gaps[gaps > 0.5 * median_step]  # Pieces of the same line do not count as separate lines.
    report["line_step_mm"] = median_step
    report["line_spacing_mm"] = float(np.median(gaps)) if len(gaps) else None
    along, transverse = samples @ direction, samples @ across
    inner = np.sort(transverse[(np.abs(along) < radius) & (np.abs(transverse) < radius)])
    report["line_gap_mm"] = float(np.max(np.diff(inner))) if len(inner) >= 2 else None
    report["line_direction"] = [float(x) for x in (direction[0] * u + direction[1] * v)]
    report["n_lines"] = int(in_main_pass.sum())
    return report


def _scan_line_runs(samples, order, min_run):
    """Separate a scan line when file indices or point spacing jump."""
    index_steps = np.diff(order)
    point_steps = np.linalg.norm(np.diff(samples, axis=0), axis=1)
    unit = int(index_steps[index_steps > 0].min()) if (index_steps > 0).any() else 1
    along = index_steps == unit
    if not along.any():
        return [], None
    median_step = float(np.median(point_steps[along]))
    breaks = np.flatnonzero(~along | (point_steps > 5.0 * median_step))
    runs = [samples[run] for run in np.split(np.arange(len(samples)), breaks + 1) if len(run) >= min_run]
    return runs, median_step


def _main_scan_pass(runs, parallel_deg):
    """Average the directions in the most common pass, weighted by each run's length."""
    dirs = np.array([np.linalg.svd(p - p.mean(axis=0), full_matrices=False)[2][0] for p in runs])
    cos = np.cos(np.radians(parallel_deg))
    counts = [(np.abs(dirs @ d0) > cos).sum() for d0 in dirs]
    ref = dirs[int(np.argmax(counts))]
    main = np.abs(dirs @ ref) > cos
    direction = sum(np.sign(direction @ ref) * direction * len(run)
                    for direction, run, in_main in zip(dirs, runs, main) if in_main)
    return direction / np.linalg.norm(direction), main
