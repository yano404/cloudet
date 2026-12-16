"""Fit the tilt of bin differences and propagate errors over the retained bins."""

from dataclasses import dataclass

import numpy as np

from cloudet.core.constants import MICRORADIANS_PER_RADIAN
from cloudet.core.covariance_numerics import largest_covariance_sigma
from cloudet.core.plane_geometry import mad_sigma_about
from cloudet.core.pose_uncertainty import scan_pose_covariance

MAX_REJECTIONS = 3  # Limit the rounds of outlying-bin rejection.
OUTLIER_SIGMAS = 3.0  # Reject bins above this multiple of the robust residual spread.
RESIDUAL_FLOOR_MM = 1e-6  # Keep numerically exact residuals in the fitted set.


@dataclass(frozen=True)
class GapTiltFit:
    """The coefficients, estimator and indices of the bins in the same fit."""

    slopes: np.ndarray
    estimator: np.ndarray
    kept: np.ndarray
    uv_mm: np.ndarray


def fit_gap_tilt(uv, heights):
    """Fit the slope using the final set of bins after outlier rejection."""
    if len(heights) < 3:
        return None
    design = np.column_stack((np.ones(len(heights)), uv - uv.mean(axis=0)))
    if np.linalg.matrix_rank(design) < 3:
        return None
    kept = np.ones(len(heights), dtype=bool)
    for _ in range(MAX_REJECTIONS):
        coefficients = np.linalg.lstsq(design[kept], heights[kept], rcond=None)[0]
        residuals = heights - design @ coefficients
        kept_residuals = residuals[kept]
        typical = np.median(kept_residuals)
        spread = mad_sigma_about(kept_residuals, typical)
        next_kept = np.abs(residuals) <= max(OUTLIER_SIGMAS * spread, RESIDUAL_FLOOR_MM)
        if np.array_equal(next_kept, kept) or next_kept.sum() < 3 or np.linalg.matrix_rank(design[next_kept]) < 3:
            break
        kept = next_kept
    estimator = np.linalg.pinv(design[kept])
    return GapTiltFit(estimator[1:] @ heights[kept], estimator[1:], kept, uv[kept])


def gap_tilt_sigmas(fit, grid, uncertainty, scan_weights, *, median_pose_weights=None):
    """Propagate pose and surface errors through each fit bin's scan coefficients."""
    pose = uncertainty.pose
    uv = fit.uv_mm
    points = grid.origin + uv[:, :1] * grid.u + uv[:, 1:] * grid.v
    jacobians = np.column_stack((np.cross(points - pose.origin, grid.normal),
                                 np.broadcast_to(grid.normal, (len(points), 3))))
    cell = np.floor(uv / uncertainty.block_mm).astype(np.int64)
    blocks, ids = np.unique(cell, axis=0, return_inverse=True)
    pose_weights = {}
    surface_covariance = np.zeros((2, 2))
    for scan, weights in scan_weights.items():
        weights = np.broadcast_to(weights, fit.kept.shape)[fit.kept]
        if not np.any(weights):
            continue
        estimator = fit.estimator * weights
        pose_weights[scan] = weights
        block_estimator = np.zeros((len(blocks), 2))
        np.add.at(block_estimator, ids.ravel(), estimator.T)
        surface_covariance += block_estimator.T @ block_estimator
    if pose_weights:
        if median_pose_weights is not None:
            pose_weights = {scan: median_pose_weights.terms[scan][:, fit.kept] for scan in pose_weights}

        def slope_derivative(combined):
            weights = combined if median_pose_weights is None else median_pose_weights.fractions(combined, fit.kept)
            return (fit.estimator * weights) @ jacobians

        covariance = scan_pose_covariance(pose, pose_weights, linearize=slope_derivative)
    else:
        covariance = np.zeros((2, 2))
    combined = covariance + uncertainty.surface_sigma_mm ** 2 * surface_covariance
    return {"tilt_sigma_urad": _max_slope_sigma(covariance),
            "tilt_sigma_with_surface_urad": _max_slope_sigma(combined)}


def _max_slope_sigma(covariance):
    symmetric = (covariance + covariance.T) * 0.5
    return largest_covariance_sigma(symmetric) * MICRORADIANS_PER_RADIAN
