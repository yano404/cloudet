"""High-precision plane fitting core.

Plane model: n . x + d = 0 with |n| = 1 (Hesse normal form).
All distances are signed distances along the unit normal, in the same
unit as the input coordinates.

Design notes
------------
* RANSAC is used only to select points (outlier rejection); the final
  plane always comes from an orthogonal least-squares fit that is fully
  under our control (see ``robust_fit_plane``).
* Statistics are reported both for the inlier set (truncated
  distribution -- underestimates the true noise) and for the full input
  set, plus a truncation-robust sigma estimate (``mad_sigma``).
* All randomness is controlled by an explicit seed for reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cloudet.core.array_backend import ArrayContext, DevicePoints, get_context

__all__ = [
    "Plane",
    "FitResult",
    "PlaneFitOptions",
    "fit_plane_lsq",
    "ransac_plane",
    "ransac_plane_open3d",
    "run_ransac",
    "robust_fit_plane",
    "residual_stats",
    "mad_sigma",
    "RANSAC_BACKENDS",
    "normalize_ransac_backend",
]


from cloudet.core.plane_geometry import (
    Plane,
    fit_plane_lsq,
    fit_plane_lsq_device,
    mad_sigma,
    residual_stats,
)
from cloudet.core.plane_ransac import (
    RANSAC_BACKENDS,
    normalize_ransac_backend,
    ransac_plane,
    ransac_plane_open3d,
    run_ransac,
)
from cloudet.core.sampling import sample_indices

_LSQ_MAX_POINTS = 300_000
_MAD_MAX_SAMPLES = 100_000


@dataclass
class FitResult:
    """A fitted plane and residual statistics on and off the inlier set."""

    plane: Plane
    inlier_mask: np.ndarray  # bool, shape (N,) on the input points
    n_iterations: int
    converged: bool
    threshold: float
    stats_inliers: dict  # truncated statistics (inliers only)
    stats_all: dict  # untruncated statistics (all input points)

    @property
    def n_inliers(self) -> int:
        """Count the selected input points included in the returned fit."""
        return int(np.count_nonzero(self.inlier_mask))


@dataclass(frozen=True)
class PlaneFitOptions:
    """Set the inlier limit, stopping criteria and sampling for a robust fit."""

    threshold: float | None = None
    sigma_factor: float = 3.0
    max_iterations: int = 50
    min_inlier_fraction: float = 0.1
    max_fit_points: int | None = _LSQ_MAX_POINTS
    seed: int = 0


def robust_fit_plane(
    points: np.ndarray,
    threshold: float | None = PlaneFitOptions.threshold,
    sigma_factor: float = PlaneFitOptions.sigma_factor,
    max_iterations: int = PlaneFitOptions.max_iterations,
    init: Plane | None = None,
    min_inlier_fraction: float = PlaneFitOptions.min_inlier_fraction,
    *,
    compute_backend: str = "auto",
    device_points: DevicePoints | None = None,
    fit_mask: np.ndarray | None = None,
    max_fit_points: int | None = PlaneFitOptions.max_fit_points,
    seed: int = PlaneFitOptions.seed,
    options: PlaneFitOptions | None = None,
) -> FitResult:
    """Iterative reweighted plane fit: LSQ -> reselect -> refit.

    Starting from ``init`` (or an LSQ fit of all points), points within
    the threshold are selected and refit until the inlier set is stable.
    If ``threshold`` is None it is chosen adaptively per iteration as
    ``sigma_factor * mad_sigma`` of the current residuals, which is
    robust against truncation bias.

    When the masked (or full) input exceeds ``max_fit_points``, the
    iterative refit runs on a seeded subsample and applies the final
    threshold once on the full input for the returned inlier mask.
    A supplied ``options`` sets the fit criteria as a group.
    """
    if options is None:
        options = PlaneFitOptions(
            threshold=threshold,
            sigma_factor=sigma_factor,
            max_iterations=max_iterations,
            min_inlier_fraction=min_inlier_fraction,
            max_fit_points=max_fit_points,
            seed=seed,
        )
    points = np.asarray(points, dtype=np.float64)
    point_count = len(points)
    if point_count < 3:
        raise ValueError("need at least 3 points")
    if fit_mask is not None:
        fit_mask = np.asarray(fit_mask, dtype=bool)
        if fit_mask.shape != (point_count,):
            raise ValueError("fit_mask must have shape (N,)")
        if np.count_nonzero(fit_mask) < 3:
            raise ValueError("need at least 3 points in fit_mask")

    context = device_points.ctx if device_points is not None else get_context(compute_backend, n_points=point_count)
    if context.name == "numpy":
        return _robust_fit_plane_cpu(points, options, init, fit_mask)
    return _robust_fit_plane_cupy(
        points, options, init, context,
        pts_dev=None if device_points is None else device_points.pts, fit_mask=fit_mask,
    )


def _adaptive_plane_threshold(residuals, options, *, ctx=None):
    threshold = options.sigma_factor * mad_sigma(residuals, max_samples=_MAD_MAX_SAMPLES, seed=options.seed, ctx=ctx)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("adaptive plane threshold must be finite and nonnegative")
    return threshold


def _robust_fit_iterate_cpu(
    fit_points: np.ndarray,
    options: PlaneFitOptions,
    init: Plane | None,
) -> tuple[Plane, float, bool, int]:
    point_count = len(fit_points)
    plane = init if init is not None else fit_plane_lsq(fit_points, compute_backend="numpy")
    distances = plane.signed_distances(fit_points)
    inlier_mask = np.ones(point_count, dtype=bool)
    random = np.random.default_rng(int(options.seed))
    converged = False
    threshold = options.threshold if options.threshold is not None else float("nan")

    for iteration in range(1, options.max_iterations + 1):
        if options.threshold is None:
            threshold = _adaptive_plane_threshold(distances[inlier_mask], options)
        next_mask = np.abs(distances) <= threshold
        if np.count_nonzero(next_mask) < max(3, int(options.min_inlier_fraction * point_count)):
            raise ValueError(
                f"too few inliers ({int(np.count_nonzero(next_mask))}) "
                f"at threshold {threshold:.6g}"
            )
        if np.array_equal(next_mask, inlier_mask) and iteration > 1:
            converged = True
            break
        inlier_mask = next_mask
        inlier_indices = np.flatnonzero(inlier_mask)
        if options.max_fit_points is not None and len(inlier_indices) > options.max_fit_points:
            sampled_indices = sample_indices(
                len(inlier_indices), options.max_fit_points, random, sparse_draws=True,
            )
            inlier_indices = inlier_indices[sampled_indices]
        plane = fit_plane_lsq(fit_points[inlier_indices], compute_backend="numpy")
        distances = plane.signed_distances(fit_points)
    return plane, float(threshold), converged, iteration


def _robust_fit_plane_cpu(points, options, init, fit_mask) -> FitResult:
    points = np.asarray(points, dtype=np.float64)
    if fit_mask is not None:
        fit_indices = np.flatnonzero(np.asarray(fit_mask, dtype=bool))
        eligible_points = points[fit_indices]
    else:
        eligible_points = points

    fit_point_count = len(eligible_points)
    fit_points = eligible_points
    if options.max_fit_points is not None and fit_point_count > int(options.max_fit_points):
        random = np.random.default_rng(int(options.seed))
        sampled_indices = sample_indices(
            fit_point_count, int(options.max_fit_points), random, sparse_draws=True,
        )
        fit_points = eligible_points[sampled_indices]

    plane, threshold, converged, iteration = _robust_fit_iterate_cpu(fit_points, options, init)

    distances = plane.signed_distances(points)
    inlier_mask = np.abs(distances) <= threshold
    if fit_mask is not None:
        inlier_mask &= np.asarray(fit_mask, dtype=bool)
        stats_all = residual_stats(distances[fit_mask])
    else:
        stats_all = residual_stats(distances)
    return FitResult(
        plane=plane,
        inlier_mask=inlier_mask,
        n_iterations=iteration,
        converged=converged,
        threshold=float(threshold),
        stats_inliers=residual_stats(distances[inlier_mask]),
        stats_all=stats_all,
    )


def _robust_fit_iterate_cupy(
    fit_points,
    context: ArrayContext,
    options: PlaneFitOptions,
    init: Plane | None,
) -> tuple[Plane, float, bool, int]:
    arrays = context.xp
    point_count = int(fit_points.shape[0])
    if init is not None:
        plane = init
    else:
        plane = fit_plane_lsq_device(fit_points, context)
    normal = context.to_device(plane.normal)
    offset = float(plane.d)
    inlier_mask = arrays.ones(point_count, dtype=bool)
    random = np.random.default_rng(int(options.seed))
    converged = False
    threshold = options.threshold if options.threshold is not None else float("nan")
    distances = fit_points @ normal + offset

    for iteration in range(1, options.max_iterations + 1):
        if options.threshold is None:
            threshold = _adaptive_plane_threshold(distances[inlier_mask], options, ctx=context)
        next_mask = arrays.abs(distances) <= threshold
        inlier_count = int(arrays.count_nonzero(next_mask).item())
        if inlier_count < max(3, int(options.min_inlier_fraction * point_count)):
            raise ValueError(
                f"too few inliers ({inlier_count}) at threshold {threshold:.6g}"
            )
        if arrays.array_equal(next_mask, inlier_mask) and iteration > 1:
            converged = True
            break
        inlier_mask = next_mask
        sample_count = int(arrays.count_nonzero(inlier_mask).item())
        if options.max_fit_points is not None and sample_count > int(options.max_fit_points):
            inlier_indices = arrays.flatnonzero(inlier_mask)
            sample_indices_on_device = arrays.asarray(
                sample_indices(sample_count, int(options.max_fit_points), random, sparse_draws=True),
                dtype=arrays.int64,
            )
            plane = fit_plane_lsq_device(fit_points[inlier_indices[sample_indices_on_device]], context)
        else:
            plane = fit_plane_lsq_device(fit_points, context, mask=inlier_mask)
        normal = context.to_device(plane.normal)
        offset = float(plane.d)
        distances = fit_points @ normal + offset
    return plane, float(threshold), converged, iteration


def _robust_fit_plane_cupy(points, options, init, context, *, pts_dev=None, fit_mask=None) -> FitResult:
    arrays = context.xp
    device_points = pts_dev if pts_dev is not None else context.to_device(points)
    device_fit_mask = context.to_device_bool(fit_mask) if fit_mask is not None else None
    fit_points = _plane_fit_samples_device(
        device_points, len(points), device_fit_mask, options.max_fit_points, options.seed, arrays,
    )

    plane, threshold, converged, iteration = _robust_fit_iterate_cupy(fit_points, context, options, init)

    normal = context.to_device(plane.normal)
    device_distances = device_points @ normal + plane.d
    device_inlier_mask = arrays.abs(device_distances) <= threshold
    if device_fit_mask is not None:
        device_inlier_mask = device_inlier_mask & device_fit_mask
    inlier_mask = context.asbool(device_inlier_mask)
    distances = context.asnumpy(device_distances)
    if fit_mask is not None:
        host_fit_mask = np.asarray(fit_mask, dtype=bool)
        stats_all = residual_stats(distances[host_fit_mask])
    else:
        stats_all = residual_stats(distances)
    return FitResult(
        plane=plane,
        inlier_mask=inlier_mask,
        n_iterations=iteration,
        converged=converged,
        threshold=float(threshold),
        stats_inliers=residual_stats(distances[inlier_mask]),
        stats_all=stats_all,
    )


def _plane_fit_samples_device(points, count, mask, max_points, seed, arrays):
    """Sample the selected points while leaving their coordinates on the device."""
    selected_count = int(arrays.count_nonzero(mask).item()) if mask is not None else count
    eligible = arrays.flatnonzero(mask) if mask is not None else None
    if max_points is not None and selected_count > int(max_points):
        random = np.random.default_rng(int(seed))
        sample = arrays.asarray(
            sample_indices(selected_count, int(max_points), random, sparse_draws=True),
            dtype=arrays.int64,
        )
        return points[eligible[sample] if eligible is not None else sample]
    return points[eligible] if eligible is not None else points
