"""Propagate registration pose covariance into fitted planes (GUI-independent).

Given planes fitted in each scan's exported frame, map them into the common
registered frame and attach a posterior covariance that combines:

* plane-fit uncertainty (surface-correlated δ that does not shrink with N,
  plus an independent term that does), and
* pose uncertainty from ``covariance.npz``, including **cross-blocks**
  between scans (``scan_columns``). Dropping those cross-terms biases the
  merged-plane and plane-pair uncertainties (see ``two-phase-design.md`` §5).

The relative gap between two planes is the signed distance of a point on A
to plane B along ``n_B``: ``s = n_B · (c_A − c_B)``. When A and B share one
scan, that quantity is SE(3)-invariant and the pose contribution cancels
identically (marker-handoff §6e).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.registration.se3 import apply, skew

__all__ = [
    "DEFAULT_DELTA_MM",
    "GapResult",
    "MergedPlane",
    "PlaneObservation",
    "PoseCovariance",
    "RegisteredPlane",
    "gap_pose_variance",
    "load_pose_covariance",
    "merge_planes",
    "plane_fit_variance",
    "plane_pair_gap",
    "register_plane",
    "scan_block",
    "twist_jacobian_point",
]

DEFAULT_DELTA_MM = 0.05


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaneObservation:
    """A plane fitted in one scan's exported frame.

    ``normal`` is unit length; ``center`` is any point on the plane (typically
    the inlier centroid). Fit variance along the normal defaults to
    :func:`plane_fit_variance` from ``n_points``, ``delta_mm``, and
    ``sigma_point_mm``; set ``fit_var_mm2`` to override.
    """

    scan: str
    normal: np.ndarray
    center: np.ndarray
    n_points: int = 1
    delta_mm: float = DEFAULT_DELTA_MM
    sigma_point_mm: float = 0.05
    fit_var_mm2: float | None = None

    def __post_init__(self) -> None:
        n = np.asarray(self.normal, dtype=np.float64).reshape(3)
        c = np.asarray(self.center, dtype=np.float64).reshape(3)
        nn = float(np.linalg.norm(n))
        if not np.isfinite(nn) or nn == 0.0:
            raise ValueError("plane normal must be finite and non-zero")
        object.__setattr__(self, "normal", n / nn)
        object.__setattr__(self, "center", c)
        object.__setattr__(self, "n_points", int(self.n_points))

    def fit_variance(self) -> float:
        if self.fit_var_mm2 is not None:
            v = float(self.fit_var_mm2)
            if not np.isfinite(v) or v < 0.0:
                raise ValueError("fit_var_mm2 must be a non-negative finite number")
            return v
        return plane_fit_variance(
            self.n_points,
            delta_mm=self.delta_mm,
            sigma_point_mm=self.sigma_point_mm,
        )


@dataclass
class PoseCovariance:
    """Posterior pose covariance of a registration (``covariance.npz`` layout).

    Twists are about :attr:`origin`. ``transforms[scan]`` maps exported
    coordinates into the registered frame. Scans absent from
    :attr:`scan_columns` are treated as fixed (zero pose covariance).
    """

    covariance: np.ndarray
    origin: np.ndarray
    scan_columns: dict[str, int]
    transforms: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.covariance = np.asarray(self.covariance, dtype=np.float64)
        self.origin = np.asarray(self.origin, dtype=np.float64).reshape(3)
        self.scan_columns = {str(k): int(v) for k, v in self.scan_columns.items()}
        self.transforms = {
            str(k): np.asarray(T, dtype=np.float64) for k, T in self.transforms.items()
        }


def plane_fit_variance(
    n_points: int,
    *,
    delta_mm: float = DEFAULT_DELTA_MM,
    sigma_point_mm: float = 0.05,
) -> float:
    """Variance (mm²) of the plane offset along its normal.

    ``delta_mm`` is a surface-correlated error that does **not** shrink with
    the number of points; ``sigma_point_mm`` is independent per-point noise
    whose contribution scales as ``1/N``.
    """
    n = max(int(n_points), 1)
    d = float(delta_mm)
    s = float(sigma_point_mm)
    if d < 0.0 or s < 0.0:
        raise ValueError("delta_mm and sigma_point_mm must be non-negative")
    return d * d + (s * s) / n


def load_pose_covariance(
    root: str | Path,
    *,
    transforms: dict[str, np.ndarray] | None = None,
) -> PoseCovariance:
    """Load ``registration/covariance.npz`` (and transforms if not given).

    When ``transforms`` is omitted, reads ``registration/transforms.json`` via
    :func:`cloudet.registration.run.load_transforms`.
    """
    root = Path(root)
    path = root / "registration" / "covariance.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as z:
        ids = [str(s) for s in z["scan_ids"]]
        cols = [int(c) for c in z["scan_columns"]]
        scan_columns = dict(zip(ids, cols))
        cov = np.asarray(z["covariance"], dtype=np.float64)
        origin = np.asarray(z["origin"], dtype=np.float64)
    if transforms is None:
        from cloudet.registration.run import load_transforms

        transforms = load_transforms(root)
        if transforms is None:
            raise FileNotFoundError(root / "registration" / "transforms.json")
    return PoseCovariance(
        covariance=cov,
        origin=origin,
        scan_columns=scan_columns,
        transforms=transforms,
    )


# ---------------------------------------------------------------------------
# Jacobians / blocks
# ---------------------------------------------------------------------------


def twist_jacobian_point(point_world, origin) -> np.ndarray:
    """3×6 Jacobian of a registered point w.r.t. the scan twist about ``origin``.

    ``δy = ω × (y − o) + τ``, so ``G = [-skew(y − o) | I]``.
    """
    y = np.asarray(point_world, dtype=np.float64).reshape(3)
    o = np.asarray(origin, dtype=np.float64).reshape(3)
    return np.hstack([-skew(y - o), np.eye(3)])


def scan_block(
    pose: PoseCovariance,
    scan_a: str,
    scan_b: str,
    *,
    include_cross: bool = True,
) -> np.ndarray:
    """6×6 block ``C[scan_a, scan_b]`` of the pose covariance.

    Missing / fixed scans yield zeros. With ``include_cross=False``, off-diagonal
    blocks (``scan_a != scan_b``) are zeroed — useful for ablation tests.
    """
    if not include_cross and scan_a != scan_b:
        return np.zeros((6, 6))
    ca = pose.scan_columns.get(scan_a)
    cb = pose.scan_columns.get(scan_b)
    if ca is None or cb is None:
        return np.zeros((6, 6))
    return pose.covariance[ca : ca + 6, cb : cb + 6].copy()


def _align_normal(n: np.ndarray, ref: np.ndarray) -> np.ndarray:
    n = np.asarray(n, dtype=np.float64).reshape(3)
    if float(n @ np.asarray(ref, dtype=np.float64).reshape(3)) < 0.0:
        return -n
    return n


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

    @property
    def plane_array(self) -> np.ndarray:
        """``[nx, ny, nz, d]`` with ``n · x + d = 0``."""
        return np.array([*self.normal, self.d], dtype=np.float64)


def register_plane(
    obs: PlaneObservation,
    pose: PoseCovariance,
    *,
    transform: np.ndarray | None = None,
) -> RegisteredPlane:
    """Map a scan-frame plane into the registered frame (nominal values only)."""
    T = pose.transforms.get(obs.scan) if transform is None else transform
    if T is None:
        raise KeyError(f"no transform for scan {obs.scan!r}")
    T = np.asarray(T, dtype=np.float64)
    n_w = T[:3, :3] @ obs.normal
    n_w = n_w / np.linalg.norm(n_w)
    c_w = apply(T, obs.center)
    return RegisteredPlane(
        scan=obs.scan,
        normal=n_w,
        center=c_w,
        fit_var_mm2=obs.fit_variance(),
        d=float(-n_w @ c_w),
    )


# ---------------------------------------------------------------------------
# Merge same physical plane across scans (GLS with cross-terms)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MergedPlane:
    """GLS-merged plane in the registered frame (offset along a common normal)."""

    normal: np.ndarray
    center: np.ndarray
    d: float
    offset: float
    offset_var_mm2: float
    offset_var_pose_mm2: float
    offset_var_fit_mm2: float
    observations: tuple[RegisteredPlane, ...]

    @property
    def offset_sigma_mm(self) -> float:
        return float(np.sqrt(max(self.offset_var_mm2, 0.0)))


def _offset_pose_jacobian(center_world, normal, origin) -> np.ndarray:
    """1×6 Jacobian of ``n · c_w`` w.r.t. the scan twist (``n`` held fixed)."""
    G = twist_jacobian_point(center_world, origin)
    return (np.asarray(normal, dtype=np.float64).reshape(3) @ G).reshape(1, 6)


def _observation_offset_covariance(
    registered: list[RegisteredPlane],
    pose: PoseCovariance,
    normal: np.ndarray,
    *,
    include_cross: bool = True,
    include_fit: bool = True,
    include_pose: bool = True,
) -> np.ndarray:
    """Full covariance of the per-observation offsets ``o_i = n · c_i``."""
    m = len(registered)
    C = np.zeros((m, m))
    Js = [
        _offset_pose_jacobian(r.center, normal, pose.origin) if include_pose else np.zeros((1, 6))
        for r in registered
    ]
    for i, ri in enumerate(registered):
        if include_fit:
            C[i, i] += float(ri.fit_var_mm2)
        for j, rj in enumerate(registered):
            if not include_pose:
                continue
            Q = scan_block(pose, ri.scan, rj.scan, include_cross=include_cross)
            C[i, j] += float((Js[i] @ Q @ Js[j].T).item())
    # Numerical symmetry.
    return 0.5 * (C + C.T)


def merge_planes(
    observations: list[PlaneObservation],
    pose: PoseCovariance,
    *,
    include_cross: bool = True,
    normal: np.ndarray | None = None,
) -> MergedPlane:
    """Merge several observations of the same physical plane (GLS).

    Normals are mapped to the registered frame, sign-aligned, and averaged
    (or replaced by ``normal`` if given). Offsets ``o_i = n · c_i`` are then
    combined with the full covariance ``J C J^T`` (pose cross-blocks included
    unless ``include_cross=False``) plus independent fit variances.
    """
    if not observations:
        raise ValueError("need at least one plane observation")
    registered = [register_plane(o, pose) for o in observations]
    if normal is None:
        n = registered[0].normal.copy()
        acc = np.zeros(3)
        for r in registered:
            acc += _align_normal(r.normal, n)
        n = acc / np.linalg.norm(acc)
    else:
        n = np.asarray(normal, dtype=np.float64).reshape(3)
        n = n / np.linalg.norm(n)

    offsets = np.array([float(n @ r.center) for r in registered], dtype=np.float64)
    C = _observation_offset_covariance(
        registered, pose, n, include_cross=include_cross
    )
    C_pose = _observation_offset_covariance(
        registered, pose, n, include_cross=include_cross, include_fit=False
    )
    C_fit = _observation_offset_covariance(
        registered, pose, n, include_cross=include_cross, include_pose=False
    )

    # GLS: minimise (o - o*1)^T W (o - o*1).
    try:
        W = np.linalg.inv(C)
    except np.linalg.LinAlgError:
        W = np.linalg.pinv(C)
    ones = np.ones(len(offsets))
    denom = float(ones @ W @ ones)
    if abs(denom) < 1e-30:
        raise ValueError("singular offset covariance in merge_planes")
    o_hat = float((ones @ W @ offsets) / denom)
    var = 1.0 / denom
    # Linear decomposition of the merged variance into pose / fit parts via
    # the same GLS weights: var_part = (1^T W C_part W 1) / (1^T W 1)^2.
    var_pose = float(ones @ W @ C_pose @ W @ ones) / (denom * denom)
    var_fit = float(ones @ W @ C_fit @ W @ ones) / (denom * denom)

    center = np.mean([r.center for r in registered], axis=0)
    # Put the representative point on the merged plane.
    center = center + (o_hat - float(n @ center)) * n
    return MergedPlane(
        normal=n,
        center=center,
        d=float(-o_hat),
        offset=o_hat,
        offset_var_mm2=float(var),
        offset_var_pose_mm2=float(max(var_pose, 0.0)),
        offset_var_fit_mm2=float(max(var_fit, 0.0)),
        observations=tuple(registered),
    )


# ---------------------------------------------------------------------------
# Plane-pair gap (marker-handoff §6e)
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
    *,
    include_cross: bool = True,
) -> float:
    """Pose-only variance of ``s = n_B · (c_A − c_B)``.

    Includes the first-order change of ``n_B`` under the twist of scan B, so
    the same-scan case cancels identically.
    """
    ca = np.asarray(center_a, dtype=np.float64).reshape(3)
    cb = np.asarray(center_b, dtype=np.float64).reshape(3)
    nb = np.asarray(normal_b, dtype=np.float64).reshape(3)
    nb = nb / np.linalg.norm(nb)
    o = pose.origin

    # δs = [((c_A−o)×n_B)^T, n_B^T] ξ_A  −  [((c_A−o)×n_B)^T, n_B^T] ξ_B
    # (see module docstring / SE(3) invariance when scan_a == scan_b).
    j = np.concatenate([np.cross(ca - o, nb), nb]).reshape(1, 6)
    Qa = scan_block(pose, scan_a, scan_a, include_cross=True)
    Qb = scan_block(pose, scan_b, scan_b, include_cross=True)
    Qab = scan_block(pose, scan_a, scan_b, include_cross=include_cross)
    # Var = j Qa j^T + j Qb j^T − j Qab j^T − j Qba j^T.
    Qba = Qab.T if include_cross else np.zeros((6, 6))
    var = float(
        (j @ Qa @ j.T + j @ Qb @ j.T - j @ Qab @ j.T - j @ Qba @ j.T).item()
    )
    return max(var, 0.0)


def plane_pair_gap(
    plane_a: PlaneObservation | RegisteredPlane | MergedPlane,
    plane_b: PlaneObservation | RegisteredPlane | MergedPlane,
    pose: PoseCovariance,
    *,
    scan_a: str | None = None,
    scan_b: str | None = None,
    include_cross: bool = True,
    point_a: np.ndarray | None = None,
) -> GapResult:
    """Signed distance of a point on A to plane B along ``n_B``, with 1σ.

    Accepts scan-frame :class:`PlaneObservation`s (registered internally),
    already-registered planes, or :class:`MergedPlane` results. When either
    side is a multi-scan merge, pass the original observations if you need
    exact cross-terms between every contributing scan; the merged-plane path
    uses the representative center and a single scan id.

    Fit contribution: ``(n_B·n_A)² var_fit_A + var_fit_B``.
    """
    ca0, sa, fa, na = _as_registered_gap_side(plane_a, pose, scan_a)
    cb, sb, fb, nb = _as_registered_gap_side(plane_b, pose, scan_b)
    ca = np.asarray(point_a, dtype=np.float64).reshape(3) if point_a is not None else ca0
    gap = float(nb @ (ca - cb))
    var_pose = gap_pose_variance(
        ca, cb, nb, pose, sa, sb, include_cross=include_cross
    )
    cos = float(nb @ na)
    var_fit = cos * cos * float(fa) + float(fb)
    var = var_pose + var_fit
    return GapResult(
        gap_mm=gap,
        sigma_mm=float(np.sqrt(max(var, 0.0))),
        sigma_pose_mm=float(np.sqrt(max(var_pose, 0.0))),
        sigma_fit_mm=float(np.sqrt(max(var_fit, 0.0))),
        var_mm2=float(var),
        var_pose_mm2=float(var_pose),
        var_fit_mm2=float(var_fit),
        normal_b=nb,
        point_a=ca.copy(),
        point_b=cb.copy(),
        scan_a=sa,
        scan_b=sb,
    )


def _as_registered_gap_side(
    plane: PlaneObservation | RegisteredPlane | MergedPlane,
    pose: PoseCovariance,
    scan: str | None,
) -> tuple[np.ndarray, str, float, np.ndarray]:
    """Return ``(center_world, scan_id, fit_var, normal_world)``."""
    if isinstance(plane, PlaneObservation):
        r = register_plane(plane, pose)
        return r.center, r.scan, r.fit_var_mm2, r.normal
    if isinstance(plane, RegisteredPlane):
        return plane.center, plane.scan, plane.fit_var_mm2, plane.normal
    if isinstance(plane, MergedPlane):
        sid = scan if scan is not None else (
            plane.observations[0].scan if plane.observations else ""
        )
        return plane.center, sid, plane.offset_var_fit_mm2, plane.normal
    raise TypeError(f"unsupported plane type: {type(plane)!r}")
