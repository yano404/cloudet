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
from cloudet.registration.se3 import apply, translate

__all__ = ["IcpResult", "pair_icp"]


@dataclass(frozen=True)
class IcpResult:
    """One ICP edge.

    ``n_inliers`` correspondences have ``|residual| <= robust_k_mm`` (all of
    them without a robust kernel); ``rmse_mm`` is their point-to-plane RMS and
    ``sigma_mm = max(rmse_mm, sensor_sigma_mm)`` the noise used for
    ``information``. ``n_information`` counts the inliers left after thinning
    (what ``information`` is built from).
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

    def to_edge(self, source: str, target: str) -> PairEdge:
        return PairEdge(
            source,
            target,
            self.transform,
            self.information,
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
) -> IcpResult:
    """Point-to-plane ICP of ``source_xyz`` onto ``target_xyz``.

    ``max_distance_mm`` is the correspondence (overlap) radius. Normals are
    estimated on the target within ``normal_radius_mm``. ``robust_k_mm`` is
    the Tukey kernel width: correspondences across edges and corners (the
    neighbouring face within ``max_distance_mm``) otherwise bias the result.
    ``None`` uses plain least squares. ``info_voxel_mm`` thins inliers before
    counting them in the information matrix; ``sensor_sigma_mm`` is the lower
    bound on the per-point noise.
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

    c = 0.5 * (src.mean(axis=0) + tgt.mean(axis=0))
    T0 = np.eye(4) if init is None else np.asarray(init, dtype=np.float64)
    init_c = translate(-c) @ T0 @ translate(c)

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

    return IcpResult(
        transform=translate(c) @ Tc @ translate(-c),
        information=H,
        information_origin=tuple(float(v) for v in c),
        n_correspondences=int(len(corr)),
        n_inliers=int(inl.sum()),
        n_information=int(len(keep)),
        rmse_mm=rmse,
        sigma_mm=sigma,
        fitness=float(reg.fitness),
    )
