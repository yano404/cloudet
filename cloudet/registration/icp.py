"""Pairwise point-to-plane ICP (Open3D) producing a joint-adjustment edge.

The only place registration calls Open3D. Input: two point arrays in their
exported frames (mm, already thinned by the caller). Output: the transform
``T`` with ``T @ x_source ≈ x_target``, a 6×6 information matrix built here
(not Open3D's point-to-point one) and correspondence statistics.

Both clouds are shifted by the **same** offset ``c`` before Open3D sees them,
and the result is mapped back: ``T = Tc(+c) @ T' @ Tc(-c)``. The information
matrix is returned about ``c`` (``information_origin``), where it is well
conditioned; :func:`cloudet.registration.adjust.adjust` re-expresses it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cloudet.registration.adjust import PairEdge, point_to_plane_information
from cloudet.registration.se3 import apply, pose_from_shifted_frames, pose_in_shifted_frames

__all__ = ["IcpResult", "pair_icp"]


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

        Same term as ``pair_icp(..., icp_shared_sigma_mm=...)``, without re-running
        ICP (for calibrating it). Do not combine with a result that already
        has it.
        """
        if self.shape_information is None:
            raise ValueError("no shape_information on this result")
        cov = _psd_pinv(self.information) + float(icp_shared_sigma_mm) ** 2 * _psd_pinv(self.shape_information)
        return _psd_pinv(cov)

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


def pair_icp(
    source_xyz,
    target_xyz,
    *,
    max_distance_mm: float = 3.0,
    normal_radius_mm: float = 5.0,
    info_voxel_mm: float = 5.0,
    sensor_sigma_mm: float = 0.01,
    robust_k_mm: float | None = 0.2,
    init=None,
    max_iterations: int = 100,
    min_correspondences: int = 100,
    icp_block_mm: float | None = None,
    icp_shared_sigma_mm: float | None = None,
) -> IcpResult:
    """Point-to-plane ICP of ``source_xyz`` onto ``target_xyz``.

    ``max_distance_mm`` is the correspondence (overlap) radius. Normals are
    estimated on the target within ``normal_radius_mm``. ``robust_k_mm`` is
    the Tukey kernel width: correspondences across edges and corners (the
    neighbouring face within ``max_distance_mm``) otherwise bias the result.
    ``None`` uses plain least squares. ``info_voxel_mm`` thins inliers before
    counting them in the information matrix; ``sensor_sigma_mm`` is the lower
    bound on the per-point noise.

    Without the next two options the per-point errors are assumed independent,
    which over-states the rotation accuracy on real scans (smooth surface
    errors of tens of µm do not average out with the number of points).
    ``icp_block_mm`` adds residuals correlated within ``icp_block_mm`` cubes,
    estimated from the residuals themselves (``n_blocks`` reports how many
    blocks). ``icp_shared_sigma_mm`` adds an error shared by the whole overlap, which
    the residuals cannot show; it has to be calibrated (loops, markers).
    """
    try:
        import open3d as o3d
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "pair_icp needs open3d (pip install 'cloudet[open3d]')"
        ) from exc

    src = np.asarray(source_xyz, dtype=np.float64).reshape(-1, 3)
    tgt = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    if len(src) < min_correspondences or len(tgt) < min_correspondences:
        raise ValueError("too few points for ICP")
    if not (sensor_sigma_mm > 0):
        raise ValueError("sensor_sigma_mm must be positive")
    if robust_k_mm is not None and not (robust_k_mm > 0):
        raise ValueError("robust_k_mm must be positive (or None)")
    if icp_block_mm is not None and not (icp_block_mm > 0):
        raise ValueError("icp_block_mm must be positive (or None)")
    if icp_shared_sigma_mm is not None and not (icp_shared_sigma_mm > 0):
        raise ValueError("icp_shared_sigma_mm must be positive (or None)")

    c = 0.5 * (src.mean(axis=0) + tgt.mean(axis=0))
    T0 = np.eye(4) if init is None else np.asarray(init, dtype=np.float64)
    init_c = pose_in_shifted_frames(T0, c)  # ICP works about the pair's centre c

    src_pc = _cloud(o3d, src - c)
    tgt_pc = _cloud(o3d, tgt - c)
    tgt_pc.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=float(normal_radius_mm), max_nn=30)
    )

    reg_mod = o3d.pipelines.registration
    criteria = reg_mod.ICPConvergenceCriteria(
        relative_fitness=1e-12, relative_rmse=1e-12, max_iteration=int(max_iterations)
    )
    # Plain least squares first: the start can be off by more than the kernel
    # width, and a tight kernel from there rejects the true correspondences.
    reg = reg_mod.registration_icp(
        src_pc,
        tgt_pc,
        float(max_distance_mm),
        init_c,
        reg_mod.TransformationEstimationPointToPlane(),
        criteria,
    )
    if robust_k_mm is not None:
        reg = reg_mod.registration_icp(
            src_pc,
            tgt_pc,
            float(max_distance_mm),
            reg.transformation,
            reg_mod.TransformationEstimationPointToPlane(
                reg_mod.TukeyLoss(k=float(robust_k_mm))
            ),
            criteria,
        )
    Tc = np.asarray(reg.transformation, dtype=np.float64)
    corr = np.asarray(reg.correspondence_set, dtype=np.int64).reshape(-1, 2)
    if len(corr) < min_correspondences:
        raise ValueError(
            f"ICP found only {len(corr)} correspondences within {max_distance_mm} mm "
            "(too little overlap?)"
        )

    p = apply(Tc, src[corr[:, 0]] - c)
    q = tgt[corr[:, 1]] - c
    n = np.asarray(tgt_pc.normals, dtype=np.float64)[corr[:, 1]]
    r = np.einsum("ij,ij->i", p - q, n)
    inl = np.ones(len(r), dtype=bool) if robust_k_mm is None else np.abs(r) <= robust_k_mm
    if int(inl.sum()) < min_correspondences:
        raise ValueError(
            f"ICP kept only {int(inl.sum())} inlier correspondences within "
            f"{robust_k_mm} mm of the target surface"
        )
    p, n, r = p[inl], n[inl], r[inl]
    rmse = float(np.sqrt(np.mean(r**2)))
    sigma = max(rmse, float(sensor_sigma_mm))

    keep = _thin_indices(p, float(info_voxel_mm))
    H = point_to_plane_information(p[keep], n[keep], sigma)
    n_blocks = 0
    if icp_block_mm is not None or icp_shared_sigma_mm is not None:
        H, n_blocks = _correlated_information(p, n, r, H, icp_block_mm, icp_shared_sigma_mm)

    return IcpResult(
        transform=pose_from_shifted_frames(Tc, c),
        information=H,
        information_origin=tuple(float(v) for v in c),
        n_correspondences=int(len(corr)),
        n_inliers=int(inl.sum()),
        n_information=int(len(keep)),
        rmse_mm=rmse,
        sigma_mm=sigma,
        fitness=float(reg.fitness),
        n_blocks=n_blocks,
        shape_information=point_to_plane_information(p, n, 1.0) / len(p),
    )


def _psd_pinv(M) -> np.ndarray:
    M = 0.5 * (M + M.T)
    return np.linalg.pinv(M, rcond=1e-12, hermitian=True)


def _correlated_information(p, n, r, H_iid, icp_block_mm, icp_shared_sigma_mm) -> tuple[np.ndarray, int]:
    """Information with spatially correlated surface errors; see :func:`pair_icp`.

    Covariance terms (``Jᵢ = [(pᵢ × nᵢ)ᵀ, nᵢᵀ]``, ``A = Σ JᵢᵀJᵢ``):

    * ``inv(H_iid)``: independent per-point noise (thinned), the floor.
    * block (``icp_block_mm``): cluster-robust ``A⁻¹ B A⁻¹``,
      ``B = Σ_b g_b g_bᵀ``, ``g_b = Σ_{i∈b} Jᵢ rᵢ`` over ``icp_block_mm`` cubes.
      Seen in the residuals: errors that vary within the overlap.
    * shared (``icp_shared_sigma_mm``): ``σ_shared² (A / N)⁻¹``, one error of size σ_shared
      shared by the whole overlap (a tilt / offset of the patch). ICP absorbs
      such an error into the transform, so the residuals cannot show it;
      it has to be given. Rotation std ≈ σ_shared / (radius of gyration).

    Directions the geometry does not constrain keep zero information.
    """
    J = np.hstack([np.cross(p, n), n])
    A = J.T @ J
    A_inv = _psd_pinv(A)
    cov = _psd_pinv(H_iid)
    G = 0
    if icp_block_mm is not None:
        keys = np.floor(p / icp_block_mm).astype(np.int64)
        _, block = np.unique(keys, axis=0, return_inverse=True)
        block = block.reshape(-1)
        G = int(block.max()) + 1
        g = np.zeros((G, 6))
        np.add.at(g, block, J * r[:, None])
        B = g.T @ g * (G / (G - 1) if G > 1 else 1.0)
        cov = cov + A_inv @ B @ A_inv
    if icp_shared_sigma_mm is not None:
        cov = cov + float(icp_shared_sigma_mm) ** 2 * len(p) * A_inv
    return _psd_pinv(cov), G
