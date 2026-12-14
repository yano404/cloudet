"""Pairwise point-to-plane ICP (Open3D) producing a joint-adjustment edge.

The only place registration calls Open3D. Input: two point arrays in their
exported frames (mm, already thinned by the caller). Output: the transform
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

from cloudet.core.plane_uncertainty import correlated_information, psd_pinv
from cloudet.data.constants import ICP_NORMAL_RADIUS_MM, ICP_ROBUST_K_MM
from cloudet.register.adjust import point_to_plane_information
from cloudet.register.adjustment_types import PairEdge
from cloudet.core.se3 import apply, pose_from_shifted_frames, pose_in_shifted_frames

__all__ = ["IcpOptions", "IcpResult", "pair_icp"]


@dataclass(frozen=True)
class IcpResult:
    """One ICP edge.

    ``n_inliers`` correspondences have ``|residual| <= robust_k_mm`` (all of
    them without a robust kernel); ``rmse_mm`` is their point-to-plane RMS and
    ``sigma_mm = max(rmse_mm, sensor_sigma_mm)`` the noise used for
    ``information``. ``n_information`` counts the inliers left after thinning
    (what ``information`` is built from); ``n_blocks`` is the number of blocks
    behind a block (``icp_block_mm``) information, 0 without it.
    ``shape_information`` is the mean per-inlier information for unit noise
    (``A / N``, about ``information_origin``): the geometry of the overlap,
    used by :meth:`with_shared_sigma`.
    """

    transform: np.ndarray
    information: np.ndarray
    information_origin: tuple[float, float, float]
    n_correspondences: int
    n_inliers: int
    n_information: int
    rmse_mm: float
    sigma_mm: float
    fitness: float
    n_blocks: int = 0
    shape_information: np.ndarray | None = None

    def with_shared_sigma(self, icp_shared_sigma_mm: float) -> np.ndarray:
        """``information`` plus an overlap-wide error of rms ``icp_shared_sigma_mm``.

        Same term as ``IcpOptions.icp_shared_sigma_mm``, without re-running
        ICP (for calibrating it). Do not combine with a result that already
        has it.
        """
        if self.shape_information is None:
            raise ValueError("no shape_information on this result")
        cov = psd_pinv(self.information) + float(icp_shared_sigma_mm) ** 2 * psd_pinv(self.shape_information)
        return psd_pinv(cov)

    def to_edge(self, source: str, target: str, information=None) -> PairEdge:
        return PairEdge(
            source,
            target,
            self.transform,
            self.information if information is None else information,
            information_origin=self.information_origin,
        )


def _cloud(o3d, xyz):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(np.ascontiguousarray(xyz, dtype=np.float64))
    return pc


def _thin_indices(points: np.ndarray, voxel_mm: float) -> np.ndarray:
    """One point per ``voxel_mm`` cube (first seen), to weaken neighbour correlation."""
    if voxel_mm <= 0:
        return np.arange(len(points))
    keys = np.floor(points / voxel_mm).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return np.sort(idx)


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
    information voxel. The optional block and overlap widths model correlated
    surface errors for the fit's information matrix.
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
    open3d = _overlap_engine()

    src = np.asarray(source_xyz, dtype=np.float64).reshape(-1, 3)
    tgt = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    _validate_overlap(src, tgt, options)

    c = 0.5 * (src.mean(axis=0) + tgt.mean(axis=0))
    T0 = np.eye(4) if init is None else np.asarray(init, dtype=np.float64)
    init_c = pose_in_shifted_frames(T0, c)  # ICP works about the pair's centre c

    reg, target_cloud = _search_overlap(open3d, src - c, tgt - c, init_c, options)
    Tc = np.asarray(reg.transformation, dtype=np.float64)
    corr = np.asarray(reg.correspondence_set, dtype=np.int64).reshape(-1, 2)
    _require_correspondences(len(corr), options.min_correspondences, options.max_distance_mm)

    p, n, r = _overlap_inliers(src, tgt, corr, Tc, c, target_cloud.normals, options)
    rmse, sigma, keep, H, n_blocks = _edge_information(p, n, r, options)

    return IcpResult(
        transform=pose_from_shifted_frames(Tc, c),
        information=H,
        information_origin=tuple(float(v) for v in c),
        n_correspondences=int(len(corr)),
        n_inliers=len(r),
        n_information=int(len(keep)),
        rmse_mm=rmse,
        sigma_mm=sigma,
        fitness=float(reg.fitness),
        n_blocks=n_blocks,
        shape_information=point_to_plane_information(p, n, 1.0) / len(p),
    )


def _overlap_engine():
    # Defer importing Open3D because reading cached overlaps does not need it.
    try:
        import open3d
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError("pair_icp needs open3d (pip install 'cloudet[open3d]')") from error
    return open3d


def _require_correspondences(count, minimum, distance_mm):
    if count < minimum:
        raise ValueError(f"ICP found only {count} correspondences within {distance_mm} mm (too little overlap?)")


def _edge_information(p, n, r, options: IcpOptions):
    """Estimate residual noise and weight the correspondences for the pose fit."""
    rmse = float(np.sqrt(np.mean(r**2)))
    sigma = max(rmse, float(options.sensor_sigma_mm))

    keep = _thin_indices(p, float(options.info_voxel_mm))
    H = point_to_plane_information(p[keep], n[keep], sigma)
    n_blocks = 0
    if options.icp_block_mm is not None or options.icp_shared_sigma_mm is not None:
        H, n_blocks = correlated_information(p, n, r, H, options.icp_block_mm, options.icp_shared_sigma_mm)

    return rmse, sigma, keep, H, n_blocks


def _validate_overlap(src, tgt, options: IcpOptions):
    """Refuse insufficient point sets and invalid settings before aligning."""
    if len(src) < options.min_correspondences or len(tgt) < options.min_correspondences:
        raise ValueError("too few points for ICP")
    if not (options.sensor_sigma_mm > 0):
        raise ValueError("sensor_sigma_mm must be positive")
    if options.robust_k_mm is not None and not (options.robust_k_mm > 0):
        raise ValueError("robust_k_mm must be positive (or None)")
    if options.icp_block_mm is not None and not (options.icp_block_mm > 0):
        raise ValueError("icp_block_mm must be positive (or None)")
    if options.icp_shared_sigma_mm is not None and not (options.icp_shared_sigma_mm > 0):
        raise ValueError("icp_shared_sigma_mm must be positive (or None)")


def _search_overlap(o3d, source, target, initial, options: IcpOptions):
    """Align the shifted clouds and retain the target cloud with its normals."""
    src_pc = _cloud(o3d, source)
    tgt_pc = _cloud(o3d, target)
    tgt_pc.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=float(options.normal_radius_mm), max_nn=30)
    )

    reg_mod = o3d.pipelines.registration
    criteria = reg_mod.ICPConvergenceCriteria(
        relative_fitness=1e-12, relative_rmse=1e-12, max_iteration=int(options.max_iterations)
    )
    # Plain least squares first: the start can be off by more than the kernel
    # width, and a tight kernel from there rejects the true correspondences.
    reg = reg_mod.registration_icp(
        src_pc,
        tgt_pc,
        float(options.max_distance_mm),
        initial,
        reg_mod.TransformationEstimationPointToPlane(),
        criteria,
    )
    if options.robust_k_mm is not None:
        reg = reg_mod.registration_icp(
            src_pc,
            tgt_pc,
            float(options.max_distance_mm),
            reg.transformation,
            reg_mod.TransformationEstimationPointToPlane(
                reg_mod.TukeyLoss(k=float(options.robust_k_mm))
            ),
            criteria,
        )
    return reg, tgt_pc


def _overlap_inliers(src, tgt, corr, Tc, c, target_normals, options: IcpOptions):
    """Keep the final pairs that agree with the target tangent planes."""
    p = apply(Tc, src[corr[:, 0]] - c)
    q = tgt[corr[:, 1]] - c
    n = np.asarray(target_normals, dtype=np.float64)[corr[:, 1]]
    r = np.einsum("ij,ij->i", p - q, n)
    inl = np.ones(len(r), dtype=bool) if options.robust_k_mm is None else np.abs(r) <= options.robust_k_mm
    if int(inl.sum()) < options.min_correspondences:
        raise ValueError(
            f"ICP kept only {int(inl.sum())} inlier correspondences within "
            f"{options.robust_k_mm} mm of the target surface"
        )
    return p[inl], n[inl], r[inl]
