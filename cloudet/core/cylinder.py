"""Cylinder geometry and geometric least-squares fitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cloudet.core.plane_geometry import plane_uv_basis

__all__ = ["Cylinder", "distances_to_axis", "refine_cylinder_geometric"]

# Bound each dimensionless tangent component of a proposed direction change.
_MAX_TANGENT_COMPONENT = 0.4

# Reject an axis estimate too short to normalize reliably.
_MIN_AXIS_NORM = 1e-12

# Keep an estimated radius positive (mm).
_MIN_RADIUS_MM = 1e-6

# Stop when the norm of the parameter update is negligible.
_MIN_PARAMETER_STEP = 1e-10

# Require this relative improvement in the sum of squared radial residuals.
_MIN_COST_IMPROVEMENT = 1e-12

# Adjust the damping weight after accepting or rejecting a trial.
_ACCEPTED_DAMPING_FACTOR = 0.4
_REJECTED_DAMPING_FACTOR = 2.5
_MIN_DAMPING = 1e-8
_MAX_DAMPING = 1e6
_STOP_DAMPING = 1e5


def distances_to_axis(
    points: np.ndarray,
    axis_point: np.ndarray,
    axis_dir: np.ndarray,
) -> np.ndarray:
    """Perpendicular distance from each point to the infinite axis.

    Uses ``sqrt(|w|^2 - (w·u)^2)`` instead of ``np.cross`` to avoid a
    temporary ``(N, 3)`` allocation.
    """
    points = np.asarray(points, dtype=np.float64, order="C")
    axis_point = np.asarray(axis_point, dtype=np.float64).reshape(3)
    direction = np.asarray(axis_dir, dtype=np.float64).reshape(3)
    direction_norm = np.linalg.norm(direction)
    if not np.isfinite(direction_norm) or direction_norm == 0.0:
        raise ValueError("axis direction must be finite and non-zero")
    direction = direction / direction_norm
    offsets = points - axis_point
    # |w × u|^2 = |w|^2 |u|^2 - (w·u)^2 with |u|=1
    offset_squared = np.einsum("ij,ij->i", offsets, offsets)
    axial_offset = offsets @ direction
    return np.sqrt(np.maximum(offset_squared - axial_offset * axial_offset, 0.0))


@dataclass(frozen=True)
class Cylinder:
    """Infinite cylinder: point on axis, unit direction, diameter (mm)."""

    point: np.ndarray  # (3,)
    direction: np.ndarray  # (3,) unit
    diameter_mm: float
    diameter_fixed: bool = False

    def __post_init__(self):
        point = np.asarray(self.point, dtype=np.float64).reshape(3)
        direction = np.asarray(self.direction, dtype=np.float64).reshape(3)
        direction_norm = np.linalg.norm(direction)
        if not np.isfinite(direction_norm) or direction_norm == 0.0:
            raise ValueError("cylinder direction must be finite and non-zero")
        direction = direction / direction_norm
        # Sign: largest-magnitude component of direction is non-negative.
        leading_axis = int(np.argmax(np.abs(direction)))
        if direction[leading_axis] < 0:
            direction = -direction
        diameter = float(self.diameter_mm)
        if not np.isfinite(diameter) or diameter <= 0.0:
            raise ValueError("diameter_mm must be finite and > 0")
        object.__setattr__(self, "point", point)
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "diameter_mm", diameter)
        object.__setattr__(self, "diameter_fixed", bool(self.diameter_fixed))

    @property
    def radius_mm(self) -> float:
        """Return the radius in millimetres."""
        return 0.5 * self.diameter_mm

    def radial_distances(self, points: np.ndarray) -> np.ndarray:
        """Return the distance from each point to the cylinder's axis."""
        return distances_to_axis(points, self.point, self.direction)

    def residuals(self, points: np.ndarray) -> np.ndarray:
        """Signed radial residual: dist_to_axis − radius."""
        return self.radial_distances(points) - self.radius_mm

    def distances(self, points: np.ndarray) -> np.ndarray:
        """Return unsigned distances from the cylindrical surface."""
        return np.abs(self.residuals(points))


def _fit_samples(points, max_points, seed):
    samples = np.asarray(points, dtype=np.float64, order="C")
    if samples.ndim != 2 or samples.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if len(samples) < 3:
        raise ValueError("need at least 3 points")
    if len(samples) <= int(max_points):
        return samples
    rng = np.random.default_rng(int(seed))
    return samples[rng.choice(len(samples), size=int(max_points), replace=False)]


def _axis_trial(parameters, residual, evaluate, damping, lock_direction, fixed):
    jacobian = _axis_jacobian(parameters, residual, evaluate)
    curvature = jacobian.T @ jacobian
    gradient = jacobian.T @ residual
    curvature.flat[:: len(parameters) + 1] += damping
    try:
        delta = -np.linalg.solve(curvature, gradient)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(delta)) or float(np.linalg.norm(delta)) < _MIN_PARAMETER_STEP:
        return None
    trial = parameters + delta
    if not lock_direction:
        trial[2] = float(np.clip(trial[2], -_MAX_TANGENT_COMPONENT, _MAX_TANGENT_COMPONENT))
        trial[3] = float(np.clip(trial[3], -_MAX_TANGENT_COMPONENT, _MAX_TANGENT_COMPONENT))
    if not fixed:
        trial[-1] = max(float(trial[-1]), _MIN_RADIUS_MM)
    return trial


def refine_cylinder_geometric(
    points: np.ndarray,
    init: Cylinder,
    *,
    max_iterations: int = 25,
    diameter_mm: float | None = None,
    diameter_fixed: bool | None = None,
    lock_direction: bool = False,
    damping: float = 1e-3,
    max_points: int = 50_000,
    seed: int = 0,
) -> Cylinder:
    """Minimize radial residuals, optionally keeping the seed direction fixed."""
    samples = _fit_samples(points, max_points, seed)
    fixed = init.diameter_fixed if diameter_fixed is None else bool(diameter_fixed)
    if fixed and diameter_mm is not None and float(diameter_mm) <= 0:
        raise ValueError("diameter_fixed requires diameter_mm > 0")
    initial_diameter = float(init.diameter_mm if diameter_mm is None else diameter_mm)
    direction = np.asarray(init.direction, dtype=np.float64).reshape(3)
    direction = direction / np.linalg.norm(direction)
    axis_point = np.asarray(init.point, dtype=np.float64).reshape(3).copy()
    centroid = samples.mean(axis=0)
    axis_point = axis_point + float((centroid - axis_point) @ direction) * direction
    radius = max(0.5 * initial_diameter, _MIN_RADIUS_MM)
    damping = float(damping)

    def residual_vec(parameters):
        trial_point, trial_direction, trial_radius = _decode_axis(
            parameters, direction, radius, centroid, lock_direction, fixed)
        return distances_to_axis(samples, trial_point, trial_direction) - trial_radius

    parameters = _pack_axis(direction, axis_point, radius, centroid, lock_direction, fixed)
    previous_cost = float(np.dot(residual_vec(parameters), residual_vec(parameters)))

    for _ in range(int(max_iterations)):
        trial = _axis_trial(parameters, residual_vec(parameters), residual_vec,
                            damping, lock_direction, fixed)
        if trial is None:
            break
        cost = float(np.dot(residual_vec(trial), residual_vec(trial)))
        if cost < previous_cost * (1.0 - _MIN_COST_IMPROVEMENT):
            axis_point, direction, radius = _decode_axis(trial, direction, radius, centroid, lock_direction, fixed)
            previous_cost = cost
            damping = max(damping * _ACCEPTED_DAMPING_FACTOR, _MIN_DAMPING)
            # Use the accepted direction as the reference for the next tangent step.
            parameters = _pack_axis(direction, axis_point, radius, centroid, lock_direction, fixed)
        else:
            damping = min(damping * _REJECTED_DAMPING_FACTOR, _MAX_DAMPING)
            if damping >= _STOP_DAMPING:
                break

    return Cylinder(
        point=axis_point,
        direction=direction,
        diameter_mm=(2.0 * radius) if not fixed else initial_diameter,
        diameter_fixed=fixed,
    )


def _pack_axis(direction, point, radius, centroid, lock_direction, fixed) -> np.ndarray:
    axis_u, axis_v = plane_uv_basis(direction, normalized=True)
    offset_u = float((point - centroid) @ axis_u)
    offset_v = float((point - centroid) @ axis_v)
    if lock_direction:
        return (
            np.array([offset_u, offset_v], dtype=np.float64)
            if fixed
            else np.array([offset_u, offset_v, radius], dtype=np.float64)
        )
    # An accepted direction defines the tangent frame for the next trial.
    if fixed:
        return np.array([offset_u, offset_v, 0.0, 0.0], dtype=np.float64)
    return np.array([offset_u, offset_v, 0.0, 0.0, radius], dtype=np.float64)


def _decode_axis(parameters, direction, radius, centroid, lock_direction, fixed) -> tuple[np.ndarray, np.ndarray, float]:
    axis_u, axis_v = plane_uv_basis(direction, normalized=True)
    trial_direction = direction
    if not lock_direction:
        trial_direction = direction + float(parameters[2]) * axis_u + float(parameters[3]) * axis_v
        direction_norm = float(np.linalg.norm(trial_direction))
        if direction_norm < _MIN_AXIS_NORM:
            trial_direction = direction
        else:
            trial_direction = trial_direction / direction_norm
        if float(trial_direction @ direction) < 0.0:
            trial_direction = -trial_direction
        axis_u, axis_v = plane_uv_basis(trial_direction, normalized=True)
    trial_point = centroid + float(parameters[0]) * axis_u + float(parameters[1]) * axis_v
    trial_point = trial_point + float((centroid - trial_point) @ trial_direction) * trial_direction
    trial_radius = radius if fixed else max(float(parameters[-1]), _MIN_RADIUS_MM)
    return trial_point, trial_direction, trial_radius


# Relative step for finite differences in the geometric fit.
_AXIS_DIFFERENCE_STEP = 1e-7


def _axis_jacobian(parameters, residuals, residual_vec):
    """Differentiate the radial residuals in the current tangent frame."""
    parameter_count = len(parameters)
    jacobian = np.empty((len(residuals), parameter_count), dtype=np.float64)
    for column in range(parameter_count):
        perturbed = parameters.copy()
        step = _AXIS_DIFFERENCE_STEP * max(1.0, abs(float(parameters[column])))
        perturbed[column] += step
        jacobian[:, column] = (residual_vec(perturbed) - residuals) / step
    return jacobian
