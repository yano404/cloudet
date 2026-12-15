"""Circle features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from cloudet.core.constants import GAUSSIAN_MAD_SCALE
from cloudet.core.plane import Plane
from cloudet.core.plane_geometry import plane_uv_basis, project_plane_coordinates
from cloudet.core.circle_refinement import (
    Circle,
    CircleFitResult,
    RIM_FINISH_BAND_MM,
    RIM_SEED_BANDS_MM,
    robust_fit_circle,
)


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
    pts = np.asarray(points, dtype=np.float64)
    n = np.asarray(plane.normal, dtype=np.float64)
    R = 0.5 * float(diameter_mm)
    cur = np.asarray(seed_center, dtype=np.float64).reshape(3)
    cur = cur - plane.signed_distances(cur[None, :])[0] * n
    res = sel = None
    for band in bands_mm:
        d = np.linalg.norm(np.cross(pts - cur, n), axis=1)  # in-plane distance
        sel = np.flatnonzero(np.abs(d - R) <= float(band))
        if len(sel) < 20:
            raise ValueError(f"too few points ({len(sel)}) within {band:g} mm of the rim")
        res = robust_fit_circle(
            pts[sel], threshold=threshold, seed=seed, plane=plane,
            diameter_mm=diameter_mm, diameter_fixed=True, ransac_iterations=ransac_iterations,
        )
        cur = np.asarray(res.circle.center, dtype=np.float64)
    res, sel, _rounds = rim_fit_finish(pts, plane, diameter_mm, cur, threshold=threshold)
    return res, sel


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
        distance = np.linalg.norm(np.cross(self.nearby - center, self.normal), axis=1)
        return self.rows[np.abs(distance - radius) <= width]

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

    Each round refines the current circle (:func:`robust_fit_circle` with
    ``init``), with no random sampling: a RANSAC each round could pick
    another consensus when a few band points change and cycle between
    centres (22 of 215 circles in one survey, up to 1 mm apart) instead of
    settling, so the result was wherever the rounds ran out and measuring
    again moved it.

    Returns ``(result, selected, rounds)``; raises ValueError when the band
    holds fewer than 20 points or the centre has not settled after
    ``max_rounds``.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = np.asarray(plane.normal, dtype=np.float64)
    R = 0.5 * float(diameter_mm)
    cur = np.asarray(center, dtype=np.float64).reshape(3)
    cur = cur - plane.signed_distances(cur[None, :])[0] * n
    moved = float("inf")
    neighborhood = _RimNeighborhood(pts, n, R + float(band_mm))
    for rounds in range(1, max_rounds + 1):
        sel = neighborhood.band(cur, R, float(band_mm))
        if len(sel) < 20:
            raise ValueError(f"too few points ({len(sel)}) within {band_mm:g} mm of the rim")
        res = robust_fit_circle(
            pts[sel], threshold=threshold, plane=plane, diameter_mm=diameter_mm, diameter_fixed=True,
            init=Circle(cur, n, float(diameter_mm), True),
        )
        new = np.asarray(res.circle.center, dtype=np.float64)
        moved = float(np.linalg.norm(np.cross(new - cur, n)))
        cur = new
        if moved < tol_mm:
            return res, sel, rounds
    raise ValueError(f"the centre has not settled after {max_rounds} rounds (last move {moved * 1e3:.1f} um)")


FACE_RING = (1.3, 2.1)


DOT_RADIUS_MM = 3.0


def _fit_plane(p: np.ndarray, start_normal: np.ndarray, *, iterations: int = 5) -> tuple[np.ndarray, float, np.ndarray]:
    """Plane ``n · x = d`` through ``p`` with outliers beyond 3 MAD dropped.

    Starts from the median height along ``start_normal`` (robust to up to
    about half of the points off the face, e.g. a step through part of the
    ring), then refits least squares on the kept points; returns
    ``(n, d, kept mask)``.
    """

    def kept(res):
        med = float(np.median(res))
        mad = GAUSSIAN_MAD_SCALE * float(np.median(np.abs(res - med)))
        return np.abs(res - med) <= max(3.0 * mad, 1e-6)

    keep = kept(p @ start_normal)
    if keep.sum() < 3:
        keep = np.ones(len(p), dtype=bool)
    for _ in range(iterations):
        c = p[keep].mean(axis=0)
        n = np.linalg.svd(p[keep] - c, full_matrices=False)[2][-1]
        new = kept((p - c) @ n)
        if new.sum() < 3 or np.array_equal(new, keep):
            break
        keep = new
    c = p[keep].mean(axis=0)
    n = np.linalg.svd(p[keep] - c, full_matrices=False)[2][-1]
    return n, float(n @ c), keep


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
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    out = {
        "face_xyz": None, "normal": None, "height_mm": None, "n_dot": 0, "height_sigma_mm": None,
        "n_ring": 0, "ring_rms_mm": None, "ring_coverage": 0.0, "ring_outlier_frac": None, "reason": None,
        "params": {"ring": [float(options.ring[0]), float(options.ring[1])], "dot_radius_mm": float(options.dot_radius_mm),
                   "slab_mm": float(options.slab_mm)},
    }
    fitted = _local_marker_face(pts, circle, up, options, out)
    if fitted is None:
        return out
    face, normal = fitted
    height = (pts - face) @ normal
    radial = np.linalg.norm((pts - face) - height[:, None] * normal, axis=1)
    dot = height[(np.abs(height) <= options.slab_mm) & (radial < options.dot_radius_mm)]
    out["n_dot"] = int(len(dot))
    if len(dot) < options.min_dot:
        out["reason"] = "few_dot_points"
        return out
    out["height_mm"] = float(np.median(dot))
    rng = np.random.default_rng(int(options.seed))
    meds = np.median(dot[rng.integers(0, len(dot), (int(options.n_bootstrap), len(dot)))], axis=1)
    out["height_sigma_mm"] = float(np.std(meds))
    return out


def _local_marker_face(points, circle, up, options, report):
    """Fit the ring and project the circle centre onto that local plane."""
    cn = np.asarray(circle.normal, dtype=np.float64)
    c0 = np.asarray(circle.center, dtype=np.float64)
    R = circle.radius_mm
    h0 = (points - c0) @ cn
    near = points[np.abs(h0) <= options.slab_mm]
    u, v = plane_uv_basis(cn)
    xy = project_plane_coordinates(near, c0, u, v)
    r = np.linalg.norm(xy, axis=1)
    in_ring = (r >= options.ring[0] * R) & (r <= options.ring[1] * R)
    report["n_ring"] = int(in_ring.sum())
    if report["n_ring"] < options.min_ring:
        report["reason"] = "few_ring_points"
        return None
    sectors = np.floor((np.arctan2(xy[in_ring, 1], xy[in_ring, 0]) + np.pi) / (2 * np.pi) * 12).astype(int) % 12
    report["ring_coverage"] = len(np.unique(sectors)) / 12.0
    n, d, keep = _fit_plane(near[in_ring], cn)
    if float(n @ np.asarray(up, dtype=np.float64)) < 0:
        n, d = -n, -d
    if abs(float(n @ cn)) < 0.5:  # more than 60° off the circle: not the sticker's face
        report["reason"] = "face_tilted"
        return None
    res = near[in_ring][keep] @ n - d
    report["ring_rms_mm"] = float(np.sqrt(np.mean(res**2)))
    report["ring_outlier_frac"] = float(1.0 - keep.mean())
    face = c0 + (d - float(n @ c0)) / float(n @ cn) * cn
    report["face_xyz"] = [float(x) for x in face]
    report["normal"] = [float(x) for x in n]
    return face, n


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
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    order = np.asarray(order, dtype=np.int64).reshape(-1)
    R = circle.radius_mm
    out = {"line_step_mm": None, "line_spacing_mm": None, "line_gap_mm": None, "line_direction": None,
           "n_lines": 0}
    u, v = plane_uv_basis(circle.normal)
    h = (pts - circle.center) @ circle.normal
    xy = project_plane_coordinates(pts, circle.center, u, v)
    sel = (np.abs(h) <= slab_mm) & (np.linalg.norm(xy, axis=1) < radius_ratio * R)
    if sel.sum() < min_points:
        return out
    sort = np.argsort(order[sel], kind="stable")
    samples = xy[sel][sort]
    runs, median_step = _scan_line_runs(samples, order[sel][sort], min_run)
    if not runs:
        return out
    direction, main = _main_scan_pass(runs, parallel_deg)
    across = np.array([-direction[1], direction[0]])
    positions = np.sort([float(np.median(run @ across)) for run, in_main in zip(runs, main) if in_main])
    gaps = np.diff(positions)
    gaps = gaps[gaps > 0.5 * median_step]  # Pieces of the same line do not count as separate lines.
    out["line_step_mm"] = median_step
    out["line_spacing_mm"] = float(np.median(gaps)) if len(gaps) else None
    along, transverse = samples @ direction, samples @ across
    inner = np.sort(transverse[(np.abs(along) < R) & (np.abs(transverse) < R)])
    out["line_gap_mm"] = float(np.max(np.diff(inner))) if len(inner) >= 2 else None
    out["line_direction"] = [float(x) for x in (direction[0] * u + direction[1] * v)]
    out["n_lines"] = int(main.sum())
    return out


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
