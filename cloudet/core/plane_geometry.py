"""Plane geometry."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from cloudet.core.calculation_errors import DegenerateGeometry
from cloudet.core.array_backend import ArrayContext, get_context
from cloudet.core.constants import GAUSSIAN_MAD_SCALE, PLANE_BASIS_SWITCH_COSINE, PLANE_SCATTER_CHUNK_POINTS


_X_AXIS = np.array([1.0, 0.0, 0.0])
_Y_AXIS = np.array([0.0, 1.0, 0.0])


def unit_direction_and_norm(direction: np.ndarray, name: str) -> tuple[np.ndarray, float]:
    """Normalize a finite, nonzero direction and return its original length."""
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError(f"{name} must be finite and non-zero")
    return direction / norm, norm


def dominant_axis_sign(direction: np.ndarray) -> float:
    """Choose the sign that makes the first largest component nonnegative."""
    dominant_component = direction[int(np.argmax(np.abs(direction)))]
    return 1.0 if dominant_component >= 0.0 else -1.0


def project_plane_coordinates(points: np.ndarray, origin: np.ndarray,
                              u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Project points onto the two axes of a plane."""
    offsets = np.asarray(points, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    return np.column_stack([offsets @ u, offsets @ v])


def normal_component(displacement: np.ndarray, unit_normal: np.ndarray):
    """Return signed distances for a vector or rows paired with unit normals."""
    if displacement.ndim == 1:
        return displacement @ unit_normal
    return np.einsum("ij,ij->i", displacement, unit_normal)


def split_normal_component(displacement: np.ndarray, unit_normal: np.ndarray):
    """Return the signed normal distance and the remaining tangent vector."""
    normal = normal_component(displacement, unit_normal)
    tangent = displacement - np.asarray(normal)[..., None] * unit_normal
    return normal, tangent


def inplane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the basis of a unit normal, retaining the x reference at the switch."""
    axis = _Y_AXIS if abs(normal @ _X_AXIS) > PLANE_BASIS_SWITCH_COSINE else _X_AXIS
    return plane_axes_from_reference(normal, axis)


def plane_uv_basis(normal: np.ndarray, *, normalized: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return a circle or patch basis with y as the reference at the switch."""
    normal = np.asarray(normal, dtype=np.float64).reshape(3)
    if not normalized:
        normal = normal / np.linalg.norm(normal)
    axis = _X_AXIS if abs(normal[0]) < PLANE_BASIS_SWITCH_COSINE else _Y_AXIS
    return plane_axes_from_reference(normal, axis)


def plane_axes_from_reference(normal: np.ndarray, reference_axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build two tangent axes from a unit normal and a non-parallel reference."""
    u = np.cross(normal, reference_axis)
    u /= np.linalg.norm(u)
    return u, np.cross(normal, u)


@dataclass(frozen=True)
class Plane:
    """Plane in Hesse normal form: normal . x + d = 0, |normal| = 1."""

    normal: np.ndarray  # shape (3,), unit length
    d: float

    def __post_init__(self):
        normal = np.asarray(self.normal, dtype=np.float64)
        normal, norm = unit_direction_and_norm(normal, "plane normal")
        sign = dominant_axis_sign(normal)
        object.__setattr__(self, "normal", sign * normal)
        object.__setattr__(self, "d", float(sign * self.d / norm))

    def signed_distances(self, points: np.ndarray) -> np.ndarray:
        """Measure each point's offset along the plane's unit normal."""
        points = np.asarray(points, dtype=np.float64)
        return points @ self.normal + self.d

    def distances(self, points: np.ndarray) -> np.ndarray:
        """Return each point's perpendicular distance to the plane."""
        return np.abs(self.signed_distances(points))

    def project_point(self, point: np.ndarray) -> np.ndarray:
        """Find the nearest point on the plane by removing the normal offset."""
        point = np.asarray(point)
        return point - self.signed_distances(point[None, :])[0] * self.normal

    def as_array(self) -> np.ndarray:
        """Return [a, b, c, d] with (a, b, c) the unit normal."""
        return np.array([*self.normal, self.d], dtype=np.float64)

    @staticmethod
    def from_array(abcd) -> "Plane":
        """Build a plane from its three normal components and offset."""
        abcd = np.asarray(abcd, dtype=np.float64)
        if abcd.shape != (4,):
            raise ValueError("expected [a, b, c, d]")
        return Plane(abcd[:3], float(abcd[3]))

    def angle_to(self, other: "Plane") -> float:
        """Angle between plane normals in radians, in [0, pi/2]."""
        cosine = np.clip(np.abs(self.normal @ other.normal), -1.0, 1.0)
        return float(np.arccos(cosine))


def mad_sigma(
    signed_residuals: np.ndarray,
    *,
    max_samples: int | None = None,
    seed: int = 0,
    ctx: ArrayContext | None = None,
) -> float:
    """Estimate robust sigma from one-dimensional signed residuals.

    The estimate is 1.4826 times the median absolute deviation.

    Insensitive to outliers and much less biased by threshold
    truncation than the plain standard deviation.

    If ``max_samples`` is set and the array is larger, MAD is estimated
    on a seeded subsample (for iterative loops). Final QC should leave
    ``max_samples=None``.
    """
    if ctx is not None and ctx.name == "cupy":
        arrays = ctx.xp
        if isinstance(signed_residuals, arrays.ndarray):
            residuals = signed_residuals.ravel()
        else:
            residuals = ctx.to_device(signed_residuals).ravel()
        if residuals.size == 0:
            return float("nan")
        if max_samples is not None and residuals.size > int(max_samples):
            random = np.random.default_rng(int(seed))
            indices = random.choice(int(residuals.size), size=int(max_samples), replace=False)
            residuals = residuals[indices]
        median = arrays.median(residuals)
        return _mad_sigma_in_array_precision(residuals, median, arrays)

    residuals = np.asarray(signed_residuals, dtype=np.float64)
    if residuals.size == 0:
        return float("nan")
    if max_samples is not None and residuals.size > int(max_samples):
        random = np.random.default_rng(int(seed))
        indices = random.choice(residuals.size, size=int(max_samples), replace=False)
        residuals = residuals[indices]
    return median_and_mad_sigma(residuals)[1]


def median_and_mad_sigma(residuals: np.ndarray) -> tuple[float, float]:
    """Return the median and robust standard deviation of nonempty residuals."""
    median = np.median(residuals)
    return float(median), _mad_sigma_in_array_precision(residuals, median, np)


def mad_sigma_about(residuals: np.ndarray, median) -> float:
    """Scale the median absolute deviation about a known median in Python float precision."""
    return GAUSSIAN_MAD_SCALE * float(_median_absolute_deviation(residuals, median, np))


def _mad_sigma_in_array_precision(residuals, median, arrays):
    return float(GAUSSIAN_MAD_SCALE * _median_absolute_deviation(residuals, median, arrays))


def _median_absolute_deviation(residuals, median, arrays):
    return arrays.median(arrays.abs(residuals - median))


def residual_stats(
    signed_residuals: np.ndarray,
    *,
    lite: bool = False,
) -> dict:
    """Summary residual statistics.

    ``lite=True`` skips ``std`` / ``rms`` / ``p95_abs`` (keeps ``mad_sigma``
    and ``max_abs``) for hot paths that only need the robust scale.
    """
    residuals = np.asarray(signed_residuals, dtype=np.float64)
    if residuals.size == 0:
        return {"n": 0}
    absolute = np.abs(residuals)
    stats = {
        "n": int(residuals.size),
        "mean": float(np.mean(residuals)),
        "mad_sigma": mad_sigma(residuals),
        "max_abs": float(np.max(absolute)),
    }
    if not lite:
        stats["std"] = float(np.std(residuals))
        stats["rms"] = float(np.sqrt(np.mean(residuals * residuals)))
        stats["p95_abs"] = float(np.percentile(absolute, 95))
    return stats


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
        raise DegenerateGeometry("need at least 3 points")

    context = get_context(compute_backend, n_points=len(points))
    if context.name == "numpy":
        return _plane_from_scatter(points)
    device_points = context.to_device(points)
    return fit_plane_lsq_device(device_points, context)


def _plane_from_scatter(points: np.ndarray) -> Plane:
    return _fit_centered_plane(points, np, np.asarray)


def _fit_centered_plane(points, array_module, to_host) -> Plane:
    anchor = points[0]
    count = len(points)
    offset_sum = array_module.zeros(3, dtype=array_module.float64)
    for start in range(0, count, PLANE_SCATTER_CHUNK_POINTS):
        chunk = points[start:start + PLANE_SCATTER_CHUNK_POINTS] - anchor
        offset_sum += chunk.sum(axis=0)
    mean_offset = offset_sum / count
    scatter = array_module.zeros((3, 3), dtype=array_module.float64)
    for start in range(0, count, PLANE_SCATTER_CHUNK_POINTS):
        centered = points[start:start + PLANE_SCATTER_CHUNK_POINTS] - anchor - mean_offset
        scatter += centered.T @ centered
    return _plane_from_covariance(to_host(scatter), to_host(anchor + mean_offset), count)


def _plane_from_covariance(scatter: np.ndarray, center: np.ndarray, count: int) -> Plane:
    if not np.isfinite(scatter).all():
        raise DegenerateGeometry("plane is undefined for non-finite points")
    eigenvalues, eigenvectors = np.linalg.eigh(scatter)
    # The separation of the two smallest eigenvalues determines the normal's stability.
    epsilon = np.finfo(scatter.dtype).eps
    coordinate_error = float(np.max(np.spacing(np.abs(center))))
    tolerance = max(epsilon * max(eigenvalues[-1], 0.0), count * coordinate_error ** 2)
    if eigenvalues[1] - eigenvalues[0] <= tolerance:
        raise DegenerateGeometry("plane is undefined: points do not span a plane")
    normal = eigenvectors[:, 0]
    return Plane(normal, -float(normal @ center))


def fit_plane_lsq_device(pts_dev, ctx: ArrayContext, mask=None) -> Plane:
    """LSQ plane from points already on device (optional boolean ``mask``)."""
    arrays = ctx.xp
    eligible_points = pts_dev if mask is None else pts_dev[mask]
    if int(eligible_points.shape[0]) < 3:
        raise DegenerateGeometry("need at least 3 points")
    return _fit_centered_plane(eligible_points, arrays, ctx.asnumpy)
