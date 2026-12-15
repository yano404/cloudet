"""Pairwise point-to-plane ICP (Open3D) producing a joint-adjustment edge.

Input: two point arrays in their exported frames (mm, already thinned by
the caller). Output: the transform
``T`` with ``T @ x_source ≈ x_target``, a 6×6 information matrix built here
(not Open3D's point-to-point one) and correspondence statistics.

Both clouds are shifted by the **same** offset ``c`` before Open3D sees them,
and the result is mapped back: ``T = Tc(+c) @ T' @ Tc(-c)``. The information
matrix is returned about ``c`` (``information_origin``), where it is well
conditioned; :func:`cloudet.register.adjust.adjust` re-expresses it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cloudet.core.open3d_backend import load_open3d
from cloudet.core.plane_uncertainty import correlated_information
from cloudet.data.constants import ICP_NORMAL_RADIUS_MM, ICP_ROBUST_K_MM
from cloudet.data.overlap_files import IcpResult
from cloudet.register.adjust import point_to_plane_information
from cloudet.register.adjustment_types import PairEdge
from cloudet.core.se3 import apply, pose_from_shifted_frames, pose_in_shifted_frames

__all__ = ["IcpOptions", "edge_from_icp", "pair_icp"]


def edge_from_icp(source: str, target: str, result: IcpResult, information=None) -> PairEdge:
    """Use an ICP result as a relative pose observation in Adjust."""
    return PairEdge(
        source,
        target,
        result.transform,
        result.information if information is None else information,
        information_origin=result.information_origin,
    )


def _cloud(open3d, xyz):
    cloud = open3d.geometry.PointCloud()
    cloud.points = open3d.utility.Vector3dVector(np.ascontiguousarray(xyz, dtype=np.float64))
    return cloud


def _thin_indices(points: np.ndarray, voxel_mm: float) -> np.ndarray:
    """One point per ``voxel_mm`` cube (first seen), to weaken neighbour correlation."""
    if voxel_mm <= 0:
        return np.arange(len(points))
    keys = np.floor(points / voxel_mm).astype(np.int64)
    _, indices = np.unique(keys, axis=0, return_index=True)
    return np.sort(indices)


@dataclass(frozen=True)
class IcpOptions:
    """Set correspondence, convergence and information parameters for scan-pair ICP."""

    max_distance_mm: float = 3.0
    normal_radius_mm: float = ICP_NORMAL_RADIUS_MM
    info_voxel_mm: float = 5.0
    sensor_sigma_mm: float = 0.01
    robust_k_mm: float | None = ICP_ROBUST_K_MM
    max_iterations: int = 100
    min_correspondences: int = 100
    icp_block_mm: float | None = None
    icp_shared_sigma_mm: float | None = None


def pair_icp(
    source_xyz,
    target_xyz,
    *,
    max_distance_mm: float = IcpOptions.max_distance_mm,
    normal_radius_mm: float = IcpOptions.normal_radius_mm,
    info_voxel_mm: float = IcpOptions.info_voxel_mm,
    sensor_sigma_mm: float = IcpOptions.sensor_sigma_mm,
    robust_k_mm: float | None = IcpOptions.robust_k_mm,
    init=None,
    max_iterations: int = IcpOptions.max_iterations,
    min_correspondences: int = IcpOptions.min_correspondences,
    icp_block_mm: float | None = IcpOptions.icp_block_mm,
    icp_shared_sigma_mm: float | None = IcpOptions.icp_shared_sigma_mm,
    options: IcpOptions | None = None,
) -> IcpResult:
    """Align a scan pair by point-to-plane ICP and estimate its information.

    Normals are estimated on the target. The distance limit selects
    correspondences and the Tukey kernel reduces bias across edges. The
    residual noise is bounded by the sensor sigma, with one point per
    information voxel. The optional block size and shared surface uncertainty
    account for correlated errors in the information matrix.
    """
    if options is None:
        options = IcpOptions(
            max_distance_mm=max_distance_mm,
            normal_radius_mm=normal_radius_mm,
            info_voxel_mm=info_voxel_mm,
            sensor_sigma_mm=sensor_sigma_mm,
            robust_k_mm=robust_k_mm,
            max_iterations=max_iterations,
            min_correspondences=min_correspondences,
            icp_block_mm=icp_block_mm,
            icp_shared_sigma_mm=icp_shared_sigma_mm,
        )
    try:
        open3d = load_open3d()
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError("pair_icp needs open3d (pip install 'cloudet[open3d]')") from error

    source_points = np.asarray(source_xyz, dtype=np.float64).reshape(-1, 3)
    target_points = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    _validate_overlap(source_points, target_points, options)

    origin = 0.5 * (source_points.mean(axis=0) + target_points.mean(axis=0))
    initial_pose = np.eye(4) if init is None else np.asarray(init, dtype=np.float64)
    shifted_initial = pose_in_shifted_frames(initial_pose, origin)

    alignment, target_cloud = _search_overlap(
        open3d, source_points - origin, target_points - origin, shifted_initial, options,
    )
    shifted_pose = np.asarray(alignment.transformation, dtype=np.float64)
    correspondences = np.asarray(alignment.correspondence_set, dtype=np.int64).reshape(-1, 2)
    _require_correspondences(len(correspondences), options.min_correspondences, options.max_distance_mm)

    inlier_points, inlier_normals, inlier_residuals = _overlap_inliers(
        source_points, target_points, correspondences, shifted_pose, origin, target_cloud.normals, options,
    )
    rmse, sigma, information_indices, information, block_count = _edge_information(
        inlier_points, inlier_normals, inlier_residuals, options,
    )

    return IcpResult(
        transform=pose_from_shifted_frames(shifted_pose, origin),
        information=information,
        information_origin=tuple(float(v) for v in origin),
        n_correspondences=int(len(correspondences)),
        n_inliers=len(inlier_residuals),
        n_information=int(len(information_indices)),
        rmse_mm=rmse,
        sigma_mm=sigma,
        fitness=float(alignment.fitness),
        n_blocks=block_count,
        shape_information=point_to_plane_information(inlier_points, inlier_normals, 1.0) / len(inlier_points),
    )


def _require_correspondences(count, minimum, distance_mm):
    if count < minimum:
        raise ValueError(f"ICP found only {count} correspondences within {distance_mm} mm (too little overlap?)")


def _edge_information(points, normals, residuals, options: IcpOptions):
    """Estimate residual noise and weight the correspondences for the pose fit."""
    rmse = float(np.sqrt(np.mean(residuals**2)))
    sigma = max(rmse, float(options.sensor_sigma_mm))

    indices = _thin_indices(points, float(options.info_voxel_mm))
    information = point_to_plane_information(points[indices], normals[indices], sigma)
    block_count = 0
    if options.icp_block_mm is not None or options.icp_shared_sigma_mm is not None:
        information, block_count = correlated_information(
            points, normals, residuals, information, options.icp_block_mm, options.icp_shared_sigma_mm,
        )

    return rmse, sigma, indices, information, block_count


def _validate_overlap(source, target, options: IcpOptions):
    """Refuse insufficient point sets and invalid settings before aligning."""
    if len(source) < options.min_correspondences or len(target) < options.min_correspondences:
        raise ValueError("too few points for ICP")
    if not (options.sensor_sigma_mm > 0):
        raise ValueError("sensor_sigma_mm must be positive")
    if options.robust_k_mm is not None and not (options.robust_k_mm > 0):
        raise ValueError("robust_k_mm must be positive (or None)")
    if options.icp_block_mm is not None and not (options.icp_block_mm > 0):
        raise ValueError("icp_block_mm must be positive (or None)")
    if options.icp_shared_sigma_mm is not None and not (options.icp_shared_sigma_mm > 0):
        raise ValueError("icp_shared_sigma_mm must be positive (or None)")


def _search_overlap(open3d, source, target, initial, options: IcpOptions):
    """Align the shifted clouds and retain the target cloud with its normals."""
    source_cloud = _cloud(open3d, source)
    target_cloud = _cloud(open3d, target)
    target_cloud.estimate_normals(
        open3d.geometry.KDTreeSearchParamHybrid(radius=float(options.normal_radius_mm), max_nn=30)
    )

    registration = open3d.pipelines.registration
    criteria = registration.ICPConvergenceCriteria(
        relative_fitness=1e-12, relative_rmse=1e-12, max_iteration=int(options.max_iterations)
    )
    # Plain least squares first: the start can be off by more than the kernel
    # width, and a tight kernel from there rejects the true correspondences.
    alignment = registration.registration_icp(
        source_cloud,
        target_cloud,
        float(options.max_distance_mm),
        initial,
        registration.TransformationEstimationPointToPlane(),
        criteria,
    )
    if options.robust_k_mm is not None:
        alignment = registration.registration_icp(
            source_cloud,
            target_cloud,
            float(options.max_distance_mm),
            alignment.transformation,
            registration.TransformationEstimationPointToPlane(
                registration.TukeyLoss(k=float(options.robust_k_mm))
            ),
            criteria,
        )
    return alignment, target_cloud


def _overlap_inliers(source, target, correspondences, shifted_pose, origin, target_normals, options: IcpOptions):
    """Keep the final pairs that agree with the target tangent planes."""
    aligned = apply(shifted_pose, source[correspondences[:, 0]] - origin)
    paired_target = target[correspondences[:, 1]] - origin
    normals = np.asarray(target_normals, dtype=np.float64)[correspondences[:, 1]]
    residuals = np.einsum("ij,ij->i", aligned - paired_target, normals)
    inliers = (
        np.ones(len(residuals), dtype=bool)
        if options.robust_k_mm is None else np.abs(residuals) <= options.robust_k_mm
    )
    if int(inliers.sum()) < options.min_correspondences:
        raise ValueError(
            f"ICP kept only {int(inliers.sum())} inlier correspondences within "
            f"{options.robust_k_mm} mm of the target surface"
        )
    return aligned[inliers], normals[inliers], residuals[inliers]
