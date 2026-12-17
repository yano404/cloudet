"""Propagate registration pose covariance into fitted planes.

Given planes fitted in each scan's exported frame, map them into the common
registered frame and attach a posterior covariance that combines:

* plane-fit uncertainty (surface error that does not shrink with N,
  plus an independent term that does), and
* pose uncertainty, including cross-blocks between scans. Those terms
  account for shared pose errors in merged-plane and plane-pair uncertainties.

The relative gap between two planes is the signed distance of a point on A
to plane B along ``n_B``: ``s = n_B · (c_A − c_B)``. When A and B share one
scan, that quantity is SE(3)-invariant and the pose contribution cancels
identically.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from math import fsum

import numpy as np

from cloudet.core.covariance_numerics import propagate_covariance, symmetric_covariance
from cloudet.core.plane_geometry import unit_direction_and_norm
from cloudet.core.plane_uncertainty import DEFAULT_SURFACE_SIGMA_MM, plane_fit_variance
from cloudet.core.se3 import apply, rotate_vector, skew

__all__ = [
    "DEFAULT_SURFACE_SIGMA_MM",
    "GapResult",
    "PlaneObservation",
    "PoseCovariance",
    "RegisteredPlane",
    "gap_pose_variance",
    "largest_point_sigma",
    "plane_fit_variance",
    "plane_pair_gap",
    "point_covariance",
    "relative_pose_covariance",
    "register_plane",
    "scan_block",
    "scan_pose_covariance",
    "symmetric_covariance",
    "twist_jacobian_point",
]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaneObservation:
    """A plane fitted in one scan's exported frame.

    ``normal`` is unit length; ``center`` is any point on the plane (typically
    the inlier centroid). Fit variance along the normal defaults to
    :func:`plane_fit_variance` from ``n_points``, ``face_sigma_mm``, and
    ``sigma_point_mm``; set ``fit_var_mm2`` to override.
    """

    scan: str
    normal: np.ndarray
    center: np.ndarray
    n_points: int = 1
    face_sigma_mm: float = DEFAULT_SURFACE_SIGMA_MM
    sigma_point_mm: float = 0.05
    fit_var_mm2: float | None = None

    def __post_init__(self) -> None:
        normal = np.asarray(self.normal, dtype=np.float64).reshape(3)
        center = np.asarray(self.center, dtype=np.float64).reshape(3)
        normal, _ = unit_direction_and_norm(normal, "plane normal")
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "n_points", int(self.n_points))

    def fit_variance(self) -> float:
        """Return the normal-direction fit variance in square millimetres."""
        if self.fit_var_mm2 is not None:
            variance = float(self.fit_var_mm2)
            if not np.isfinite(variance) or variance < 0.0:
                raise ValueError("fit_var_mm2 must be a non-negative finite number")
            return variance
        return plane_fit_variance(
            self.n_points,
            face_sigma_mm=self.face_sigma_mm,
            sigma_point_mm=self.sigma_point_mm,
        )


class PoseStatus(Enum):
    """How the uncertainty of one registered scan is known."""

    FIXED = "fixed"
    ESTIMATED = "estimated"
    ABSENT = "absent"


@dataclass
class PoseCovariance:
    """Posterior pose covariance of a registration (``covariance.npz`` layout).

    Twists are about :attr:`origin`. ``transforms[scan]`` maps exported
    coordinates into the registered frame. A fixed scan has no pose covariance.
    Callers constructing synthetic covariances can omit `fixed_scans` to treat
    transforms without columns as fixed.
    """

    covariance: np.ndarray
    origin: np.ndarray
    scan_columns: dict[str, int]
    transforms: dict[str, np.ndarray] = field(default_factory=dict)
    fixed_scans: frozenset[str] | None = None

    def __post_init__(self) -> None:
        self.covariance = np.asarray(self.covariance, dtype=np.float64)
        self.origin = np.asarray(self.origin, dtype=np.float64).reshape(3)
        self.scan_columns = {str(scan): int(column) for scan, column in self.scan_columns.items()}
        self.transforms = {
            str(scan): np.asarray(transform, dtype=np.float64)
            for scan, transform in self.transforms.items()
        }

    def status(self, scan: str) -> PoseStatus:
        """Whether a pose is fixed, estimated, or missing its covariance."""
        if scan in self.scan_columns:
            return PoseStatus.ESTIMATED
        if self.fixed_scans is None or scan in self.fixed_scans:
            return PoseStatus.FIXED
        return PoseStatus.ABSENT


# ---------------------------------------------------------------------------
# Jacobians / blocks
# ---------------------------------------------------------------------------


def twist_jacobian_point(point_world, origin) -> np.ndarray:
    """3×6 Jacobian of a registered point w.r.t. the scan twist about ``origin``.

    ``Δy = ω × (y − o) + τ``, so ``G = [-skew(y − o) | I]``.
    """
    y = np.asarray(point_world, dtype=np.float64).reshape(3)
    o = np.asarray(origin, dtype=np.float64).reshape(3)
    return np.hstack([-skew(y - o), np.eye(3)])


def point_covariance(twist_covariance, point_world, origin) -> np.ndarray:
    """Propagate a scan twist covariance to a point in the same frame."""
    jacobian = twist_jacobian_point(point_world, origin)
    # The inverse normal matrix can differ by roundoff across the diagonal.
    # Use the same average as the stored pose covariance before propagating.
    covariance = symmetric_covariance(np.asarray(twist_covariance, dtype=np.float64))
    return propagate_covariance(jacobian, covariance, "point position")


def largest_point_sigma(twist_covariance, point_world, origin) -> tuple[float, np.ndarray]:
    """Return the largest position standard deviation and its direction."""
    covariance = point_covariance(twist_covariance, point_world, origin)
    variances, directions = np.linalg.eigh(covariance)
    return float(np.sqrt(max(variances[-1], 0.0))), directions[:, -1]


def scan_block(
    pose: PoseCovariance,
    scan_a: str,
    scan_b: str,
) -> np.ndarray:
    """6×6 block ``C[scan_a, scan_b]`` of the pose covariance.

    Fixed scans yield zeros.
    """
    for scan in (scan_a, scan_b):
        if pose.status(scan) is PoseStatus.ABSENT:
            raise ValueError(f"{scan}: pose covariance is missing; Adjust again")
    column_a = pose.scan_columns.get(scan_a)
    column_b = pose.scan_columns.get(scan_b)
    if column_a is None or column_b is None:
        return np.zeros((6, 6))
    return pose.covariance[column_a : column_a + 6, column_b : column_b + 6].copy()


def scan_pose_covariance(
    pose: PoseCovariance,
    terms: Mapping[str, np.ndarray],
    *,
    linearize: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Combine the terms of each pose before linearizing and propagating their correlations."""
    by_column = {}
    for scan, term in terms.items():
        if pose.status(scan) is PoseStatus.ABSENT:
            raise ValueError(f"{scan}: pose covariance is missing; Adjust again")
        column = pose.scan_columns.get(scan)
        if column is not None and np.any(term):
            by_column.setdefault(column, []).append(term)
    if not by_column:
        term = next(iter(terms.values()))
        size = len(linearize(term) if linearize is not None else term)
        return np.zeros((size, size))

    columns = sorted(by_column)
    gradients = []
    for column in columns:
        blocks = by_column[column]
        if len(blocks) == 1:
            combined = blocks[0]
        else:
            entries = np.vstack([block.ravel() for block in blocks])
            summed = np.array([fsum(values) for values in entries.T])
            combined = summed.reshape(blocks[0].shape)
        gradients.append(linearize(combined) if linearize is not None else combined)
    indices = (np.asarray(columns)[:, None] + np.arange(6)).ravel()
    joint = pose.covariance[np.ix_(indices, indices)]
    return propagate_covariance(np.concatenate(gradients, axis=1), joint, "scan pose covariance")


def relative_pose_covariance(jacobian: np.ndarray, pose: PoseCovariance, scan_a: str, scan_b: str) -> np.ndarray:
    """Propagate the difference of two registered poses through one or more derivatives."""
    if scan_a == scan_b:
        return scan_pose_covariance(pose, {scan_a: np.zeros_like(jacobian)})
    return scan_pose_covariance(pose, {scan_a: jacobian, scan_b: -jacobian})


# ---------------------------------------------------------------------------
# Register one plane
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegisteredPlane:
    """Plane mapped into the registered frame, with fit variance along the normal."""

    scan: str
    normal: np.ndarray
    center: np.ndarray
    fit_var_mm2: float
    d: float


def register_plane(
    obs: PlaneObservation,
    pose: PoseCovariance,
    *,
    transform: np.ndarray | None = None,
) -> RegisteredPlane:
    """Map a scan-frame plane into the registered frame (nominal values only)."""
    scan_transform = pose.transforms.get(obs.scan) if transform is None else transform
    if scan_transform is None:
        raise KeyError(f"no transform for scan {obs.scan!r}")
    scan_transform = np.asarray(scan_transform, dtype=np.float64)
    normal_world = rotate_vector(scan_transform, obs.normal)
    normal_world = normal_world / np.linalg.norm(normal_world)
    center_world = apply(scan_transform, obs.center)
    return RegisteredPlane(
        scan=obs.scan,
        normal=normal_world,
        center=center_world,
        fit_var_mm2=obs.fit_variance(),
        d=float(-normal_world @ center_world),
    )


# ---------------------------------------------------------------------------
# Plane-pair gap
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GapResult:
    """Signed distance of a point on A to plane B along ``n_B``, with 1σ."""

    gap_mm: float
    sigma_mm: float
    sigma_pose_mm: float
    sigma_fit_mm: float
    var_mm2: float
    var_pose_mm2: float
    var_fit_mm2: float
    normal_b: np.ndarray
    point_a: np.ndarray
    point_b: np.ndarray
    scan_a: str
    scan_b: str


def gap_pose_variance(
    center_a: np.ndarray,
    center_b: np.ndarray,
    normal_b: np.ndarray,
    pose: PoseCovariance,
    scan_a: str,
    scan_b: str,
) -> float:
    """Pose-only variance of ``s = n_B · (c_A − c_B)``.

    Includes the first-order change of ``n_B`` under the twist of scan B, so
    the same-scan case cancels identically.
    """
    center = np.asarray(center_a, dtype=np.float64).reshape(3)
    unit_normal = np.asarray(normal_b, dtype=np.float64).reshape(3)
    unit_normal = unit_normal / np.linalg.norm(unit_normal)

    # Common twists cancel, so the same Jacobian multiplies both twists with opposite signs.
    jacobian = np.concatenate([np.cross(center - pose.origin, unit_normal), unit_normal]).reshape(1, 6)
    return relative_pose_covariance(jacobian, pose, scan_a, scan_b).item()


def plane_pair_gap(
    plane_a: PlaneObservation | RegisteredPlane,
    plane_b: PlaneObservation | RegisteredPlane,
    pose: PoseCovariance,
    *,
    point_a: np.ndarray | None = None,
) -> GapResult:
    """Signed distance of a point on A to plane B along ``n_B``, with 1σ.

    Accepts scan-frame :class:`PlaneObservation`s (registered internally) or
    already-registered planes.

    Fit contribution: ``(n_B·n_A)² var_fit_A + var_fit_B``.
    """
    center_a, scan_a, fit_a, normal_a = _as_registered_gap_side(plane_a, pose)
    center_b, scan_b, fit_b, normal_b = _as_registered_gap_side(plane_b, pose)
    sample_a = np.asarray(point_a, dtype=np.float64).reshape(3) if point_a is not None else center_a
    gap = float(normal_b @ (sample_a - center_b))
    var_pose = gap_pose_variance(sample_a, center_b, normal_b, pose, scan_a, scan_b)
    cosine = float(normal_b @ normal_a)
    var_fit = cosine * cosine * float(fit_a) + float(fit_b)
    var = var_pose + var_fit
    return GapResult(
        gap_mm=gap,
        sigma_mm=float(np.sqrt(max(var, 0.0))),
        sigma_pose_mm=float(np.sqrt(max(var_pose, 0.0))),
        sigma_fit_mm=float(np.sqrt(max(var_fit, 0.0))),
        var_mm2=float(var),
        var_pose_mm2=float(var_pose),
        var_fit_mm2=float(var_fit),
        normal_b=normal_b,
        point_a=sample_a.copy(),
        point_b=center_b.copy(),
        scan_a=scan_a,
        scan_b=scan_b,
    )


def _as_registered_gap_side(
    plane: PlaneObservation | RegisteredPlane,
    pose: PoseCovariance,
) -> tuple[np.ndarray, str, float, np.ndarray]:
    """Return ``(center_world, scan_id, fit_var, normal_world)``."""
    if isinstance(plane, PlaneObservation):
        registered = register_plane(plane, pose)
        return registered.center, registered.scan, registered.fit_var_mm2, registered.normal
    if isinstance(plane, RegisteredPlane):
        return plane.center, plane.scan, plane.fit_var_mm2, plane.normal
    raise TypeError(f"unsupported plane type: {type(plane)!r}")
