"""Plane geometry."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from cloudet.core.array_backend import ArrayContext, get_context


@dataclass(frozen=True)
class Plane:
    """Plane in Hesse normal form: normal . x + d = 0, |normal| = 1."""

    normal: np.ndarray  # shape (3,), unit length
    d: float

    def __post_init__(self):
        n = np.asarray(self.normal, dtype=np.float64)
        norm = np.linalg.norm(n)
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError("plane normal must be finite and non-zero")
        n = n / norm
        # Sign convention: largest-magnitude component of the normal is
        # positive, so that the same physical plane always gets the same
        # representation.
        k = int(np.argmax(np.abs(n)))
        sign = 1.0 if n[k] >= 0 else -1.0
        object.__setattr__(self, "normal", sign * n)
        object.__setattr__(self, "d", float(sign * self.d / norm))

    def signed_distances(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        return points @ self.normal + self.d

    def distances(self, points: np.ndarray) -> np.ndarray:
        return np.abs(self.signed_distances(points))

    def as_array(self) -> np.ndarray:
        """Return [a, b, c, d] with (a, b, c) the unit normal."""
        return np.array([*self.normal, self.d], dtype=np.float64)

    @staticmethod
    def from_array(abcd) -> "Plane":
        abcd = np.asarray(abcd, dtype=np.float64)
        if abcd.shape != (4,):
            raise ValueError("expected [a, b, c, d]")
        return Plane(abcd[:3], float(abcd[3]))

    def angle_to(self, other: "Plane") -> float:
        """Angle between plane normals in radians, in [0, pi/2]."""
        c = np.clip(np.abs(self.normal @ other.normal), -1.0, 1.0)
        return float(np.arccos(c))


def mad_sigma(
    signed_residuals: np.ndarray,
    *,
    max_samples: int | None = None,
    seed: int = 0,
    ctx: ArrayContext | None = None,
) -> float:
    """Robust sigma estimate: 1.4826 * median absolute deviation.

    Insensitive to outliers and much less biased by threshold
    truncation than the plain standard deviation.

    If ``max_samples`` is set and the array is larger, MAD is estimated
    on a seeded subsample (for iterative loops). Final QC should leave
    ``max_samples=None``.
    """
    if ctx is not None and ctx.name == "cupy":
        xp = ctx.xp
        import cupy as cp

        if isinstance(signed_residuals, cp.ndarray):
            r = signed_residuals.ravel()
        else:
            r = ctx.to_device(signed_residuals).ravel()
        if r.size == 0:
            return float("nan")
        if max_samples is not None and r.size > int(max_samples):
            rng = np.random.default_rng(int(seed))
            idx = rng.choice(int(r.size), size=int(max_samples), replace=False)
            r = r[idx]
        med = xp.median(r)
        return float(1.4826 * xp.median(xp.abs(r - med)))

    r = np.asarray(signed_residuals, dtype=np.float64)
    if r.size == 0:
        return float("nan")
    if max_samples is not None and r.size > int(max_samples):
        rng = np.random.default_rng(int(seed))
        r = r[rng.choice(r.size, size=int(max_samples), replace=False)]
    return float(1.4826 * np.median(np.abs(r - np.median(r))))


def residual_stats(
    signed_residuals: np.ndarray,
    *,
    lite: bool = False,
) -> dict:
    """Summary residual statistics.

    ``lite=True`` skips ``std`` / ``rms`` / ``p95_abs`` (keeps ``mad_sigma``
    and ``max_abs``) for hot paths that only need the robust scale.
    """
    r = np.asarray(signed_residuals, dtype=np.float64)
    if r.size == 0:
        return {"n": 0}
    a = np.abs(r)
    out = {
        "n": int(r.size),
        "mean": float(np.mean(r)),
        "mad_sigma": mad_sigma(r),
        "max_abs": float(np.max(a)),
    }
    if not lite:
        out["std"] = float(np.std(r))
        out["rms"] = float(np.sqrt(np.mean(r * r)))
        out["p95_abs"] = float(np.percentile(a, 95))
    return out


def fit_plane_lsq(
    points: np.ndarray,
    *,
    compute_backend: str = "auto",
) -> Plane:
    """Orthogonal least-squares plane through ``points``.

    Minimises the sum of squared perpendicular distances (total least
    squares). The normal is the eigenvector of the 3x3 scatter matrix
    with the smallest eigenvalue; memory stays O(1) beyond the input.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if len(points) < 3:
        raise ValueError("need at least 3 points")

    ctx = get_context(compute_backend, n_points=len(points))
    if ctx.name == "numpy":
        return _plane_from_scatter(points)
    pts = ctx.to_device(points)
    return fit_plane_lsq_device(pts, ctx)


def _plane_from_scatter(points: np.ndarray) -> Plane:
    points = np.asarray(points, dtype=np.float64)
    n = len(points)
    centroid = points.mean(axis=0)
    cov = points.T @ points
    cov -= n * np.outer(centroid, centroid)
    return _plane_from_covariance(cov, centroid, points, np.asarray)


def _plane_from_covariance(covariance, centroid, points, to_host) -> Plane:
    scatter = to_host(covariance)
    center = to_host(centroid)
    if not np.isfinite(scatter).all():
        raise ValueError("plane is undefined for non-finite points")
    eigenvalues, eigenvectors = np.linalg.eigh(scatter)
    tolerance = np.finfo(scatter.dtype).eps
    if eigenvalues[1] <= tolerance * (abs(eigenvalues[-1]) + len(points) * float(center @ center)):
        # Subtracting moments can hide a small second dimension far from the origin.
        centered = points - centroid
        eigenvalues, eigenvectors = np.linalg.eigh(to_host(centered.T @ centered))
    if eigenvalues[1] <= tolerance * max(eigenvalues[-1], 0):
        raise ValueError("plane is undefined: points do not span a plane")
    normal = eigenvectors[:, 0]
    return Plane(normal, -float(normal @ center))


def fit_plane_lsq_device(pts_dev, ctx: ArrayContext, mask=None) -> Plane:
    """LSQ plane from points already on device (optional boolean ``mask``)."""
    xp = ctx.xp
    sub = pts_dev if mask is None else pts_dev[mask]
    n = int(sub.shape[0])
    if n < 3:
        raise ValueError("need at least 3 points")
    centroid = sub.mean(axis=0)
    cov = sub.T @ sub - n * xp.outer(centroid, centroid)
    return _plane_from_covariance(cov, centroid, sub, ctx.asnumpy)
