"""Cylinder picking."""

from __future__ import annotations

import time
import numpy as np
from cloudet.core.cylinder import CYLINDER_PICK_MAX_BALL_POINTS, distances_to_axis
from cloudet.core.plane import Plane, fit_plane_lsq


_CYLINDER_MIN_SHELL_POINTS = 20


def resolve_cylinder_shell_mm(
    radius_mm: float,
    *,
    shell_half_width_mm: float | None = None,
    axial_half_length_mm: float | None = None,
) -> tuple[float, float]:
    """Resolve cylinder shell half-thickness and axial half-length (mm).

    ``0`` / ``None`` means auto: radial ``max(6, 0.15·r)``, axial
    ``max(40, 1.0·r)``.
    """
    r = max(float(radius_mm), 1e-6)
    if shell_half_width_mm is None or float(shell_half_width_mm) <= 0.0:
        half_w = float(max(6.0, 0.15 * r))
    else:
        half_w = float(shell_half_width_mm)
    if axial_half_length_mm is None or float(axial_half_length_mm) <= 0.0:
        half_len = float(max(40.0, 1.0 * r))
    else:
        half_len = float(axial_half_length_mm)
    return half_w, half_len


def pick_cylinder_region(
    points: np.ndarray,
    clicked: np.ndarray,
    ball_idx: np.ndarray,
    *,
    diameter_mm: float | None = None,
    shell_half_width_mm: float | None = None,
    axial_half_length_mm: float | None = None,
    max_ball_points: int = CYLINDER_PICK_MAX_BALL_POINTS,
    timings: dict | None = None,
) -> tuple[np.ndarray, Plane]:
    """Filter a seed ball to a cylindrical shell around a PCA axis.

    1. PCA axis from the ball (largest-variance direction).
    2. Seed radius = ``diameter_mm/2`` if given, else median distance to axis
       among points near the click.
    3. Keep points with ``|radial − r| ≤ shell_half_width`` and axial distance
       from the click projection within ``axial_half_length``.

    Returns filtered indices and a coarse LSQ plane for group bookkeeping.

    Never promotes the full cloud to float64 — only the seed-ball subset
    is copied (and subsampled if larger than ``max_ball_points``).
    """
    # Index into the caller's array as-is (often float32); do not cast all points.
    points_all = np.asarray(points)
    ball_idx = np.asarray(ball_idx, dtype=np.int64)
    clicked = np.asarray(clicked, dtype=np.float64).reshape(3)
    t0 = time.perf_counter()
    if len(ball_idx) < 3:
        raise ValueError(
            f"cylinder pick: too few points in seed ball ({len(ball_idx)}; "
            "increase Pick local radius or click a denser area)"
        )

    max_ball = max(3, int(max_ball_points))
    n_ball_raw = int(len(ball_idx))
    rng = np.random.default_rng(0)
    if n_ball_raw > max_ball:
        ball_idx = ball_idx[rng.choice(n_ball_raw, size=max_ball, replace=False)]

    # Promote only the (possibly subsampled) ball — not the whole cloud.
    pts = np.asarray(points_all[ball_idx], dtype=np.float64, order="C")
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    cov = centered.T @ centered
    evals, evecs = np.linalg.eigh(cov)
    u = evecs[:, int(np.argmax(evals))]
    u = u / np.linalg.norm(u)

    # Prefer axis through the click neighborhood: axis point near click.
    axis_point = clicked - float((clicked - centroid) @ u) * u
    radial = distances_to_axis(pts, axis_point, u)
    # Local ring estimate: points within 25 mm of the click (Euclidean).
    near = np.linalg.norm(pts - clicked, axis=1) <= 25.0
    if int(np.count_nonzero(near)) >= 20:
        seed_r = float(np.median(radial[near]))
    else:
        seed_r = float(np.median(radial))
    if diameter_mm is not None and float(diameter_mm) > 0:
        seed_r = 0.5 * float(diameter_mm)
    if not np.isfinite(seed_r) or seed_r <= 0:
        seed_r = 40.0

    half_w, half_len = resolve_cylinder_shell_mm(
        seed_r,
        shell_half_width_mm=shell_half_width_mm,
        axial_half_length_mm=axial_half_length_mm,
    )

    t_ax = (pts - clicked) @ u
    shell = (np.abs(radial - seed_r) <= half_w) & (np.abs(t_ax) <= half_len)
    keep = ball_idx[shell]
    if len(keep) < 50:
        # Loosen shell once so tiny ducts / sparse scans still get a seed.
        shell = (np.abs(radial - seed_r) <= 2.0 * half_w) & (
            np.abs(t_ax) <= 2.0 * half_len
        )
        keep = ball_idx[shell]
    if len(keep) < _CYLINDER_MIN_SHELL_POINTS:
        raise ValueError("cylinder pick: too few points in the shell (check the diameter or shell width)")

    sample = keep
    if len(keep) > 5000:
        sample = keep[rng.choice(len(keep), size=5000, replace=False)]
    plane = fit_plane_lsq(np.asarray(points_all[sample], dtype=np.float64))
    if timings is not None:
        timings.update({
            "local_fit_s": time.perf_counter() - t0,
            "progressive_s": 0.0,
            "accumulate_s": 0.0,
            "n_candidates": int(len(keep)),
            "n_ball": n_ball_raw,
            "n_ball_used": int(len(ball_idx)),
            "seed_radius_mm": float(seed_r),
            "shell_half_width_mm": float(half_w),
            "axial_half_length_mm": float(half_len),
            "pick_mode": "cylinder_shell",
        })
    return keep.astype(np.int64, copy=False), plane


def pick_cylinder_region_from_cylinder(
    points: np.ndarray,
    ball_idx: np.ndarray,
    cylinder,
    *,
    anchor: np.ndarray | None = None,
    shell_half_width_mm: float | None = None,
    axial_half_length_mm: float | None = None,
    max_ball_points: int = CYLINDER_PICK_MAX_BALL_POINTS,
    timings: dict | None = None,
) -> tuple[np.ndarray, Plane]:
    """Filter a seed ball using a known cylinder axis / radius.

    Used after a 3-point circumference seed: PCA is skipped; the shell is
    centered on ``cylinder.point`` / ``cylinder.direction`` / radius.
    ``anchor`` (default: cylinder axis point) limits axial extent.
    """
    from cloudet.core.cylinder import Cylinder

    if not isinstance(cylinder, Cylinder):
        raise TypeError("cylinder must be a Cylinder")
    points_all = np.asarray(points)
    ball_idx = np.asarray(ball_idx, dtype=np.int64)
    t0 = time.perf_counter()
    if len(ball_idx) < 3:
        raise ValueError(
            f"cylinder pick: too few points in seed ball ({len(ball_idx)})"
        )

    max_ball = max(3, int(max_ball_points))
    n_ball_raw = int(len(ball_idx))
    rng = np.random.default_rng(0)
    if n_ball_raw > max_ball:
        ball_idx = ball_idx[rng.choice(n_ball_raw, size=max_ball, replace=False)]

    pts = np.asarray(points_all[ball_idx], dtype=np.float64, order="C")
    u = np.asarray(cylinder.direction, dtype=np.float64).reshape(3)
    u = u / np.linalg.norm(u)
    axis_point = np.asarray(cylinder.point, dtype=np.float64).reshape(3)
    seed_r = float(cylinder.radius_mm)
    if anchor is None:
        anchor = axis_point
    else:
        anchor = np.asarray(anchor, dtype=np.float64).reshape(3)

    half_w, half_len = resolve_cylinder_shell_mm(
        seed_r,
        shell_half_width_mm=shell_half_width_mm,
        axial_half_length_mm=axial_half_length_mm,
    )

    radial = distances_to_axis(pts, axis_point, u)
    t_ax = (pts - anchor) @ u
    shell = (np.abs(radial - seed_r) <= half_w) & (np.abs(t_ax) <= half_len)
    keep = ball_idx[shell]
    if len(keep) < 50:
        shell = (np.abs(radial - seed_r) <= 2.0 * half_w) & (
            np.abs(t_ax) <= 2.0 * half_len
        )
        keep = ball_idx[shell]
    if len(keep) < _CYLINDER_MIN_SHELL_POINTS:
        raise ValueError("cylinder pick: too few points in the shell (check the diameter or shell width)")

    sample = keep
    if len(keep) > 5000:
        sample = keep[rng.choice(len(keep), size=5000, replace=False)]
    plane = fit_plane_lsq(np.asarray(points_all[sample], dtype=np.float64))
    if timings is not None:
        timings.update({
            "local_fit_s": time.perf_counter() - t0,
            "progressive_s": 0.0,
            "accumulate_s": 0.0,
            "n_candidates": int(len(keep)),
            "n_ball": n_ball_raw,
            "n_ball_used": int(len(ball_idx)),
            "seed_radius_mm": float(seed_r),
            "shell_half_width_mm": float(half_w),
            "axial_half_length_mm": float(half_len),
            "pick_mode": "cylinder_shell_3pt",
        })
    return keep.astype(np.int64, copy=False), plane
