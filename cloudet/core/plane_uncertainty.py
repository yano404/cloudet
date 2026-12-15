"""Uncertainty of plane fits and their comparisons, including spatially shared errors."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy.optimize import brentq

from cloudet.core.cell_means import cell_means
from cloudet.core.constants import DEFAULT_SURFACE_SIGMA_MM


class _FaceGeometry(Protocol):
    corners: np.ndarray
    normal: np.ndarray
    center: np.ndarray
    sigma_point_mm: float
    label: str

def psd_pinv(matrix) -> np.ndarray:
    """Invert the supported directions of a positive semidefinite matrix."""
    symmetric_matrix = 0.5 * (matrix + matrix.T)
    return np.linalg.pinv(symmetric_matrix, rcond=1e-12, hermitian=True)


def correlated_information(
    points, normals, residuals, independent_information, icp_block_mm, icp_shared_sigma_mm,
) -> tuple[np.ndarray, int]:
    """Information with spatially correlated surface errors; see :func:`pair_icp`.

    Covariance terms (``Jᵢ = [(pᵢ × nᵢ)ᵀ, nᵢᵀ]``, ``A = Σ JᵢᵀJᵢ``):

    * ``inv(independent_information)``: independent per-point noise (thinned), the floor.
    * block (``icp_block_mm``): cluster-robust ``A⁻¹ B A⁻¹``,
      ``B = Σ_b g_b g_bᵀ``, ``g_b = Σ_{i∈b} Jᵢ rᵢ`` over ``icp_block_mm`` cubes.
      Seen in the residuals: errors that vary within the overlap.
    * shared (``icp_shared_sigma_mm``): ``σ_shared² (A / N)⁻¹``, one error of size σ_shared
      shared by the whole overlap (a tilt / offset of the patch). ICP absorbs
      such an error into the transform, so the residuals cannot show it;
      it has to be given. Rotation std ≈ σ_shared / (radius of gyration).

    Directions the geometry does not constrain keep zero information.
    """
    jacobian = np.hstack([np.cross(points, normals), normals])
    normal_matrix = jacobian.T @ jacobian
    normal_inverse = psd_pinv(normal_matrix)
    covariance = psd_pinv(independent_information)
    block_count = 0
    if icp_block_mm is not None:
        block_coordinates = np.floor(points / icp_block_mm).astype(np.int64)
        _, block_indices = np.unique(block_coordinates, axis=0, return_inverse=True)
        block_indices = block_indices.reshape(-1)
        block_count = int(block_indices.max()) + 1
        block_gradients = np.zeros((block_count, 6))
        np.add.at(block_gradients, block_indices, jacobian * residuals[:, None])
        block_correction = block_count / (block_count - 1) if block_count > 1 else 1.0
        gradient_moments = block_gradients.T @ block_gradients * block_correction
        covariance = covariance + normal_inverse @ gradient_moments @ normal_inverse
    if icp_shared_sigma_mm is not None:
        covariance = covariance + float(icp_shared_sigma_mm) ** 2 * len(points) * normal_inverse
    return psd_pinv(covariance), block_count


def plane_fit_variance(
    n_points: int,
    *,
    face_sigma_mm: float = DEFAULT_SURFACE_SIGMA_MM,
    sigma_point_mm: float = 0.05,
) -> float:
    """Variance (mm²) of the plane offset along its normal.

    ``face_sigma_mm`` is a surface-correlated error that does **not** shrink with
    the number of points; ``sigma_point_mm`` is independent per-point noise
    whose contribution scales as ``1/N``.
    """
    point_count = max(int(n_points), 1)
    face_sigma = float(face_sigma_mm)
    point_sigma = float(sigma_point_mm)
    if face_sigma < 0.0 or point_sigma < 0.0:
        raise ValueError("face_sigma_mm and sigma_point_mm must be non-negative")
    return face_sigma * face_sigma + (point_sigma * point_sigma) / point_count


def delta_from_gaps(g_mm, v0_mm2, cos2=None, *, rounds: int = 50) -> tuple[float, float]:
    """``(σ_surface², 1σ of σ_surface²)`` (mm²) from gaps ``g`` with known variances ``v0``
    besides surface error (see above). σ_surface² is held at ≥ 0."""
    squared_gaps = np.asarray(g_mm, dtype=np.float64) ** 2
    known_variances = np.asarray(v0_mm2, dtype=np.float64)
    surface_factors = np.ones_like(known_variances) * 2.0 if cos2 is None else 1.0 + np.asarray(cos2, dtype=np.float64)
    if not squared_gaps.size or squared_gaps.shape != known_variances.shape:
        raise ValueError("expected gaps and variances with matching nonempty shapes")
    surface_factors = np.broadcast_to(surface_factors, known_variances.shape)
    if (not np.all(np.isfinite(squared_gaps)) or not np.all(np.isfinite(known_variances))
            or np.any(known_variances < 0)):
        raise ValueError("expected finite gaps and nonnegative variances")
    if not np.all(np.isfinite(surface_factors)) or np.any(surface_factors <= 0):
        raise ValueError("expected positive variance factors")
    exact_inputs = known_variances == 0
    if np.any(exact_inputs):
        exact_factors = surface_factors[exact_inputs]
        initial = float(np.sum(squared_gaps[exact_inputs] / exact_factors ** 2) / np.sum(1 / exact_factors))
        if initial == 0:
            return 0.0, 0.0
        surface_variance = initial
    else:
        surface_variance = 0.0
    for _ in range(rounds):
        weights = 1.0 / (known_variances + surface_factors * surface_variance) ** 2
        weighted_excess = np.sum(weights * (squared_gaps - known_variances))
        next_variance = max(float(weighted_excess / np.sum(weights * surface_factors)), 0.0)
        if next_variance == 0 and exact_inputs.any():
            def balance(variance):
                # Cancel the common factor 1/variance² before evaluating the boundary.
                scaled_weights = np.zeros_like(known_variances)
                scaled_weights[exact_inputs] = 1.0 / surface_factors[exact_inputs] ** 2
                total_variances = known_variances[~exact_inputs] + surface_factors[~exact_inputs] * variance
                scaled_weights[~exact_inputs] = (variance / total_variances) ** 2
                return float(np.sum(scaled_weights * (squared_gaps - known_variances - surface_factors * variance)))

            if balance(0) <= 0 or balance(surface_variance) > 0:
                raise ValueError("the gaps do not determine a finite surface variance")
            fraction = brentq(lambda scale: balance(surface_variance * scale), 0.0, 1.0, xtol=np.finfo(float).eps)
            surface_variance *= fraction
            if surface_variance <= 0:
                raise ValueError("surface variance is below the precision of the input")
            break
        if abs(next_variance - surface_variance) <= 1e-12:
            surface_variance = next_variance
            break
        surface_variance = next_variance
    weights = 1.0 / (known_variances + surface_factors * surface_variance) ** 2
    # Gaussian squared gaps give the estimate variance 2 Σw / (Σwk)².
    standard_error = float(np.sqrt(2.0 * np.sum(weights)) / np.sum(weights * surface_factors))
    return surface_variance, standard_error


def region_offsets(
    points: np.ndarray, plane: _FaceGeometry, *, grid: int = 3, min_points: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Offsets (mm, along the normal) of the regions of a ``grid`` × ``grid``
    cut of the face's inlier extent from the face's own least-squares plane,
    and each region's point count (regions with fewer than ``min_points``
    are left out)."""
    coordinates = np.asarray(points, dtype=np.float64)
    normal, center = plane.normal, plane.center
    first_side = plane.corners[1] - plane.corners[0]
    second_side = plane.corners[3] - plane.corners[0]
    first_length, second_length = float(np.linalg.norm(first_side)), float(np.linalg.norm(second_side))
    if first_length <= 0 or second_length <= 0:
        return np.zeros(0), np.zeros(0, dtype=int)
    first_side, second_side = first_side / first_length, second_side / second_length
    from_corner = coordinates - plane.corners[0]
    first_coordinate, second_coordinate = from_corner @ first_side, from_corner @ second_side
    heights = (coordinates - center) @ normal
    design = np.c_[np.ones(len(coordinates)), first_coordinate, second_coordinate]
    coefficients, *_ = np.linalg.lstsq(design, heights, rcond=None)
    residuals = heights - design @ coefficients
    first_index = np.clip((first_coordinate / first_length * grid).astype(int), 0, grid - 1)
    second_index = np.clip((second_coordinate / second_length * grid).astype(int), 0, grid - 1)
    cell_indices = first_index * grid + second_index
    means, counts = cell_means(
        cell_indices, (residuals,), cell_count=grid * grid, minimum_count=min_points, pairwise=True,
    )
    return means[:, 0], counts


def gap_height_sigmas(center_jacobian, pose_covariance, coefficient_norm_squared, surface_sigma_mm):
    """Propagate the height of a face gap with pose and surface errors."""
    variance = max(float(center_jacobian @ pose_covariance @ center_jacobian), 0.0)
    surface_variance = coefficient_norm_squared * surface_sigma_mm ** 2
    return {"sigma_um": float(np.sqrt(variance)) * 1e3,
            "sigma_with_surface_um": float(np.sqrt(variance + surface_variance)) * 1e3}
