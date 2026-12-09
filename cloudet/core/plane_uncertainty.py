"""Uncertainty of plane fits and their comparisons, including spatially shared errors."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from cloudet.core.constants import (
    DEFAULT_MAX_TILT_REGIONS,
    DEFAULT_SURFACE_SIGMA_MM,
    MIN_REGIONS_MEASURED,
)

class _FaceGeometry(Protocol):
    corners: np.ndarray
    normal: np.ndarray
    center: np.ndarray
    sigma_point_mm: float
    label: str




def psd_pinv(M) -> np.ndarray:
    M = 0.5 * (M + M.T)
    return np.linalg.pinv(M, rcond=1e-12, hermitian=True)


def correlated_information(p, n, r, H_iid, icp_block_mm, icp_shared_sigma_mm) -> tuple[np.ndarray, int]:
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
    A_inv = psd_pinv(A)
    cov = psd_pinv(H_iid)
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
    return psd_pinv(cov), G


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
    n = max(int(n_points), 1)
    d = float(face_sigma_mm)
    s = float(sigma_point_mm)
    if d < 0.0 or s < 0.0:
        raise ValueError("face_sigma_mm and sigma_point_mm must be non-negative")
    return d * d + (s * s) / n


def face_axes(plane: _FaceGeometry) -> tuple[np.ndarray, np.ndarray, float, float]:
    a1 = plane.corners[1] - plane.corners[0]
    a2 = plane.corners[3] - plane.corners[0]
    L1, L2 = float(np.linalg.norm(a1)), float(np.linalg.norm(a2))
    return a1 / L1, a2 / L2, L1, L2


def face_tilt_covariance(points: np.ndarray, plane: _FaceGeometry, *, region_mm: float, face_sigma_mm: float,
                         min_points: int = 50,
                         max_regions: int | None = DEFAULT_MAX_TILT_REGIONS) -> tuple[np.ndarray, dict]:
    """The 2 × 2 covariance (rad²) of a face's tilt about its in-plane axes ``a1``, ``a2`` (the long
    and short sides of its inlier extent), as ``evaluate-faces --estimate-delta`` sees a face: cut
    into regions of ``region_mm`` (at least 2 along each side), each region's mean offset has an
    error of variance v + σ²/N_k independent between regions; the tilt is that of a plane fitted
    to the regions' offsets (GLS; its covariance (AᵀWA)⁻¹, A = [1, u_k, v_k] about the centroid).
    v is the regions' measured scatter about the face's own plane (K − 3 degrees of freedom, less
    the point noise; clipped at 0) when there are at least MIN_REGIONS_MEASURED regions, else σ_surface².
    At most ``max_regions`` regions count as independent: with K above it the covariance is scaled
    by K / max_regions (as many regions' worth; None: no cap). Until detector faces show how their
    errors correlate, this keeps large faces from a tilt error that shrinks with their size."""
    pts = np.asarray(points, dtype=np.float64)
    n, c = plane.normal, plane.center
    a1, a2, L1, L2 = face_axes(plane)
    n1 = max(2, int(round(L1 / float(region_mm))))
    n2 = max(2, int(round(L2 / float(region_mm))))
    q = pts - plane.corners[0]
    s1, s2 = q @ a1, q @ a2
    h = (pts - c) @ n
    A_pts = np.c_[np.ones(len(pts)), s1, s2]
    coef, *_ = np.linalg.lstsq(A_pts, h, rcond=None)
    r = h - A_pts @ coef
    cell = np.clip((s1 / L1 * n1).astype(int), 0, n1 - 1) * n2 + np.clip((s2 / L2 * n2).astype(int), 0, n2 - 1)
    u0, v0 = float((c - plane.corners[0]) @ a1), float((c - plane.corners[0]) @ a2)
    rows, offs, counts = [], [], []
    for k in range(n1 * n2):
        m = cell == k
        if int(m.sum()) >= min_points:
            rows.append([1.0, float(s1[m].mean()) - u0, float(s2[m].mean()) - v0])
            offs.append(float(r[m].mean()))
            counts.append(int(m.sum()))
    K = len(rows)
    sigma_point = float(plane.sigma_point_mm)
    info = {"n_regions": K, "region_mm": float(region_mm)}
    if K < 3:
        raise ValueError(f"{plane.label}: {K} region(s) of {region_mm:g} mm with {min_points}+ points: its tilt "
                         "cannot be estimated")
    noise = sigma_point ** 2 / np.asarray(counts, dtype=np.float64)
    if K >= MIN_REGIONS_MEASURED:
        v = max(float(np.sum(np.square(offs))) / (K - 3) - float(noise.mean()), 0.0)
        info.update(source="regions", region_sigma_mm=float(np.sqrt(v)))
    else:
        v = float(face_sigma_mm) ** 2
        info.update(source="delta", region_sigma_mm=float(face_sigma_mm))
    A = np.asarray(rows)
    W = np.diag(1.0 / (v + noise))
    cov = np.linalg.inv(A.T @ W @ A)[1:, 1:]
    cov = 0.5 * (cov + cov.T)
    counted = K if max_regions is None else min(K, int(max_regions))
    if counted < K:
        cov = cov * (K / counted)
    info["counted_regions"] = counted
    info["tilt_urad"] = [float(np.sqrt(max(x, 0.0))) * 1e6 for x in np.diag(cov)]
    return cov, info


def delta_from_gaps(g_mm, v0_mm2, cos2=None, *, rounds: int = 50) -> tuple[float, float]:
    """``(σ_surface², 1σ of σ_surface²)`` (mm²) from gaps ``g`` with known variances ``v0``
    besides surface error (see above). σ_surface² is held at ≥ 0."""
    g2 = np.asarray(g_mm, dtype=np.float64) ** 2
    v0 = np.asarray(v0_mm2, dtype=np.float64)
    k = np.ones_like(v0) * 2.0 if cos2 is None else 1.0 + np.asarray(cos2, dtype=np.float64)
    if not g2.size or g2.shape != v0.shape:
        raise ValueError("expected gaps and variances with matching nonempty shapes")
    k = np.broadcast_to(k, v0.shape)
    if not np.all(np.isfinite(g2)) or not np.all(np.isfinite(v0)) or np.any(v0 < 0):
        raise ValueError("expected finite gaps and nonnegative variances")
    if not np.all(np.isfinite(k)) or np.any(k <= 0):
        raise ValueError("expected positive variance factors")
    exact = v0 == 0
    if np.any(exact):
        initial = float(np.sum(g2[exact] / k[exact] ** 2) / np.sum(1 / k[exact]))
        if initial == 0:
            return 0.0, 0.0
        d2 = initial
    else:
        d2 = 0.0
    for _ in range(rounds):
        w = 1.0 / (v0 + k * d2) ** 2
        new = max(float(np.sum(w * (g2 - v0)) / np.sum(w * k)), 0.0)
        if new == 0 and exact.any():
            from scipy.optimize import brentq

            def balance(variance):
                # Cancel the common factor 1/variance² before evaluating the boundary.
                scaled_weights = np.zeros_like(v0)
                scaled_weights[exact] = 1.0 / k[exact] ** 2
                scaled_weights[~exact] = (variance / (v0[~exact] + k[~exact] * variance)) ** 2
                return float(np.sum(scaled_weights * (g2 - v0 - k * variance)))

            if balance(0) <= 0 or balance(d2) > 0:
                raise ValueError("the gaps do not determine a finite surface variance")
            fraction = brentq(lambda scale: balance(d2 * scale), 0.0, 1.0, xtol=np.finfo(float).eps)
            d2 *= fraction
            if d2 <= 0:
                raise ValueError("surface variance is below the precision of the input")
            break
        if abs(new - d2) <= 1e-12:
            d2 = new
            break
        d2 = new
    w = 1.0 / (v0 + k * d2) ** 2
    # Var(g²) = 2 (v0 + kσ_surface²)² for a Gaussian gap; with these weights the estimate's variance is 2 / (Σ w k)²·Σ w
    se = float(np.sqrt(2.0 * np.sum(w)) / np.sum(w * k))
    return d2, se


def region_offsets(points: np.ndarray, plane: _FaceGeometry, *, grid: int = 3, min_points: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Offsets (mm, along the normal) of the regions of a ``grid`` × ``grid``
    cut of the face's inlier extent from the face's own least-squares plane,
    and each region's point count (regions with fewer than ``min_points``
    are left out)."""
    pts = np.asarray(points, dtype=np.float64)
    n, c = plane.normal, plane.center
    a1 = plane.corners[1] - plane.corners[0]
    a2 = plane.corners[3] - plane.corners[0]
    L1, L2 = float(np.linalg.norm(a1)), float(np.linalg.norm(a2))
    if L1 <= 0 or L2 <= 0:
        return np.zeros(0), np.zeros(0, dtype=int)
    a1, a2 = a1 / L1, a2 / L2
    q = pts - plane.corners[0]
    s1, s2 = q @ a1, q @ a2
    h = (pts - c) @ n
    A = np.c_[np.ones(len(pts)), s1, s2]  # the face's own plane (offset + two tilts) about n
    coef, *_ = np.linalg.lstsq(A, h, rcond=None)
    r = h - A @ coef
    i1 = np.clip((s1 / L1 * grid).astype(int), 0, grid - 1)
    i2 = np.clip((s2 / L2 * grid).astype(int), 0, grid - 1)
    cell = i1 * grid + i2
    off, cnt = [], []
    for k in range(grid * grid):
        m = cell == k
        if int(m.sum()) >= min_points:
            off.append(float(r[m].mean()))
            cnt.append(int(m.sum()))
    return np.asarray(off), np.asarray(cnt, dtype=int)


def gap_fit_uncertainty(jc, Q, c2, face_gap_surface_sigma_mm, face_gap_block_mm,
                        X, use, cu, cv, origin, u, v, pose_origin, n, have_tilt):
    """Gap and tilt errors from the relative pose and correlated surface bins."""
    var = max(float(jc @ Q @ jc), 0.0)
    out = {}
    out["sigma_um"] = float(np.sqrt(var)) * 1e3
    out["sigma_with_surface_um"] = float(np.sqrt(var + c2 * face_gap_surface_sigma_mm ** 2)) * 1e3
    if have_tilt:
        # the fit's 3 × 3 covariance only: L (3 × N) times the bins' gap covariance, never N × N
        L = np.linalg.pinv(X[use])
        C = np.c_[cu, cv][use]
        P3 = origin + C[:, :1] * u + C[:, 1:] * v
        J = np.c_[np.cross(P3 - pose_origin, n), np.tile(n, (len(P3), 1))]  # gap per bin over the pose (6)
        LJ = L @ J
        Cg = LJ @ Q @ LJ.T
        # each scan's surface error, common within a square of side face_gap_block_mm: sum L's columns per square
        cell = np.floor(C / face_gap_block_mm).astype(np.int64)
        _u, ids = np.unique(cell, axis=0, return_inverse=True)
        W = np.zeros((3, len(_u)))
        np.add.at(W.T, ids.ravel(), L.T)
        Cgd = Cg + c2 * face_gap_surface_sigma_mm ** 2 * (W @ W.T)
        for name, M in (("tilt_sigma_urad", Cg), ("tilt_sigma_with_surface_urad", Cgd)):
            out[name] = float(np.sqrt(max(np.linalg.eigvalsh(M[1:, 1:]).max(), 0.0))) * 1e6
    return out
