"""Joint adjustment of scan poses from marker observations and ICP edges.

Unknowns: a rigid correction per enabled, non-fixed scan (6) and the position
of every used marker (3). Fixed scans define the frame and get the identity.

Observations:

* **markers** — scan ``s`` measured marker ``m`` at ``x`` (scan's exported
  frame): ``T_s @ x - X_m = 0`` with weight ``1 / sigma**2`` per coordinate.
  A sticker with a ``normal`` and ``sigma_n_mm`` / ``sigma_t_mm`` is weighted
  by the covariance ``sigma_n² n nᵀ + sigma_t² (I − n nᵀ)`` (``n`` turned
  with its scan): good along its face normal, poorer in the face. Its two
  parts are variance classes of their own, ``markers:<kind>:normal`` and
  ``markers:<kind>:tangent``.
* **photogrammetry** — point ``p`` (photogrammetry frame) is sticker ``m``:
  ``s R p + t - X_m = 0``. The similarity ``(R, t, s)`` from the
  photogrammetry frame to the common one is unknown too (7, or 6 with the
  scale held at 1). The points are weighted together by the inverse of one
  covariance matrix over all of them (block-diagonal for now; correlated
  photogrammetry errors fit the same form). Variance class ``photogrammetry``.
* **edges** — ICP between ``source`` and ``target`` gave ``T_ij`` with
  ``T_ij @ x_source ≈ x_target`` (exported frames) and a 6×6 information
  matrix on a correction of the source relative to the target. Residual
  ``log(T_i @ inv(T_ij) @ inv(T_j))``.

Everything is solved about a common ``origin`` (default: centroid of the
inputs) so coordinates of a few thousand mm do not mix rotation and
translation badly. Results are returned in the exported frame:
``x_registered = transforms[s] @ x_exported``.

Diagnostics report per-class normalized residuals and variance
factors (optionally re-weighted by variance component estimation), with one
class per marker class (cones ``markers``, stickers ``markers:sticker``, …)
and one for the edges; per-scan
posterior uncertainty at the scan's center (weak directions) and the number of
links from a fixed scan.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

import numpy as np

from cloudet.data.constants import STRONG_P, SUSPECT_P
from cloudet.data.markers import DEFAULT_CLASS, MarkerSet
from cloudet.data.markers import STICKER_CLASS
from cloudet.data.photogrammetry import Similarity
from cloudet.data.scans import ScanSet
from cloudet.register import adjustment_observations as obs_mod
from cloudet.register.adjustment_observations import marker_class_key
from cloudet.core.se3 import (
    inverse_transform,
    transform_point,
    pose_from_shifted_frames,
    pose_in_shifted_frames,
    skew,
    so3_log,
    twist_retract,
)

__all__ = [
    "Adjustment",
    "ClassStats",
    "EdgeResidual",
    "ObservationResidual",
    "OutlierTest",
    "PairEdge",
    "PhotoObservations",
    "PhotoResidual",
    "PhotoResult",
    "ScanDiagnostics",
    "UndeterminedScans",
    "adjust",
    "marker_class_key",
    "point_to_plane_information",
]

# Relative eigenvalue (after Jacobi scaling) below which the normal matrix is
# treated as singular: some scan / marker is not determined by the data.
_SINGULAR_REL = 1e-12


class UndeterminedScans(ValueError):
    """The observations leave these scans' positions undetermined: not linked to a fixed scan,
    or linked too weakly (``scans``: their ids). Adjusting without them is the caller's choice."""

    def __init__(self, message: str, scans):
        super().__init__(message)
        self.scans = tuple(scans)


@dataclass(frozen=True)
class PairEdge:
    """ICP result between two scans (exported frames, mm).

    ``transform`` maps source points onto the target: ``T @ x_source ≈ x_target``.
    ``information`` is 6×6 on a twist ``(omega, t)`` of the source relative to
    the target, about ``information_origin``.
    """

    source: str
    target: str
    transform: np.ndarray
    information: np.ndarray
    information_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if self.source == self.target:
            raise ValueError(f"edge {self.source!r}: source and target are the same scan")
        T = np.asarray(self.transform, dtype=np.float64)
        H = np.asarray(self.information, dtype=np.float64)
        if T.shape != (4, 4) or not np.all(np.isfinite(T)):
            raise ValueError(f"edge {self.source}->{self.target}: transform must be finite 4×4")
        if H.shape != (6, 6) or not np.all(np.isfinite(H)):
            raise ValueError(f"edge {self.source}->{self.target}: information must be finite 6×6")
        object.__setattr__(self, "transform", T)
        object.__setattr__(self, "information", 0.5 * (H + H.T))
        object.__setattr__(
            self, "information_origin", tuple(float(v) for v in self.information_origin)
        )


@dataclass(frozen=True)
class PhotoObservations:
    """Photogrammetry points matched to stickers.

    ``xyz`` (N×3, mm) in the photogrammetry frame; point ``names[i]`` is
    sticker ``markers[i]``. ``covariance`` (3N×3N, mm²) over all points:
    block-diagonal for independent points, full for correlated ones.
    ``initial``: the similarity photogrammetry → common frame to start from
    (the matching's). ``fixed_scale``: the scale is held at 1.
    """

    names: tuple[str, ...]
    markers: tuple[str, ...]
    xyz: np.ndarray
    covariance: np.ndarray
    initial: Similarity
    fixed_scale: bool = False

    def __post_init__(self) -> None:
        xyz = np.asarray(self.xyz, dtype=np.float64).reshape(-1, 3)
        C = np.asarray(self.covariance, dtype=np.float64)
        n = len(xyz)
        if len(self.names) != n or len(self.markers) != n:
            raise ValueError("photogrammetry: names, markers and xyz must have the same length")
        if len(set(self.markers)) != n or len(set(self.names)) != n:
            raise ValueError("photogrammetry: a point or a sticker is used twice")
        if C.shape != (3 * n, 3 * n) or not np.all(np.isfinite(C)):
            raise ValueError("photogrammetry: covariance must be a finite 3N×3N matrix")
        C = 0.5 * (C + C.T)
        try:
            np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            raise ValueError("photogrammetry: covariance must be positive definite") from None
        object.__setattr__(self, "xyz", xyz)
        object.__setattr__(self, "covariance", C)
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "markers", tuple(self.markers))


# Leave-one-out test levels (chi-square tail probability of an observation against the prediction
# without it): below SUSPECT_P "suspect", below STRONG_P "strongly suspect".



@dataclass(frozen=True)
class OutlierTest:
    """One observation (3 coordinates) against the adjustment without it: ``chi2`` of its gap to
    the prediction over the predicted covariance (the observation's own as weighted plus that of
    the prediction), ``dof`` the directions the others determine (3 unless some are not
    checked by anything else), ``p`` its chi-square tail probability. Computed exactly for the
    linearised model (Baarda's test for the group: the same as adjusting again without it with
    the weights kept)."""

    chi2: float
    dof: int
    p: float

    @property
    def level(self) -> str:
        """"strong" (p < STRONG_P), "suspect" (p < SUSPECT_P) or "ok"."""
        return "strong" if self.p < STRONG_P else "suspect" if self.p < SUSPECT_P else "ok"

    def to_doc(self) -> dict:
        """As saved (transforms.json, leave_one_out.json)."""
        return {"chi2": round(float(self.chi2), 4), "dof": int(self.dof), "p": float(f"{self.p:.4g}"), "level": self.level}


def _vec(v, nd: int = 6) -> list[float]:
    return [round(float(x), nd) for x in np.asarray(v).ravel()]


def _test_doc(t) -> dict | None:
    return None if t is None else t.to_doc()


@dataclass(frozen=True)
class PhotoResidual:
    """A photogrammetry point moved into the common frame minus its sticker's
    estimated position. ``normal``: the sticker's normal (registered);
    ``covariance``: the point's 3×3 block as weighted."""

    name: str
    marker: str
    residual_mm: np.ndarray
    covariance: np.ndarray
    normal: np.ndarray | None = None
    test: OutlierTest | None = None  # None: nothing else checks it (its sticker has no other observation)

    @property
    def residual_normal_mm(self) -> float | None:
        return None if self.normal is None else float(self.residual_mm @ self.normal)

    @property
    def residual_tangent_mm(self) -> float | None:
        if self.normal is None:
            return None
        return float(np.linalg.norm(self.residual_mm - (self.residual_mm @ self.normal) * self.normal))

    @property
    def normalized(self) -> float:
        return float(np.sqrt(self.residual_mm @ np.linalg.solve(self.covariance, self.residual_mm)))

    def to_doc(self) -> dict:
        """As saved in transforms.json's photogrammetry points."""
        return {"name": self.name, "marker": self.marker, "residual_mm": _vec(self.residual_mm, 5),
                "residual_normal_mm": None if self.normal is None else round(self.residual_normal_mm, 5),
                "residual_tangent_mm": None if self.normal is None else round(self.residual_tangent_mm, 5),
                "normalized": round(self.normalized, 3),
                "sigma_mm": round(float(np.sqrt(np.trace(self.covariance) / 3)), 6), "test": _test_doc(self.test)}


@dataclass
class PhotoResult:
    """The estimated similarity photogrammetry → common frame and its
    covariance over (rotation, translation of the photogrammetry centroid,
    ln scale) (6×6 with the scale held)."""

    similarity: Similarity
    covariance: np.ndarray
    centroid: np.ndarray  # of the used points, photogrammetry frame
    residuals: list[PhotoResidual] = field(default_factory=list)
    unused: list[str] = field(default_factory=list)  # points of stickers no scan observes

    @property
    def rotation_std_rad(self) -> float:
        return float(np.sqrt(max(np.linalg.eigvalsh(self.covariance[:3, :3])[-1], 0.0)))

    @property
    def translation_std_mm(self) -> float:
        return float(np.sqrt(max(np.linalg.eigvalsh(self.covariance[3:6, 3:6])[-1], 0.0)))

    @property
    def scale_std(self) -> float | None:
        """Relative (= of ln scale); None with the scale held."""
        return None if self.covariance.shape[0] < 7 else float(np.sqrt(max(self.covariance[6, 6], 0.0)))

    def to_doc(self) -> dict:
        """As saved in transforms.json (``{"unused", "points": []}`` when no point was used)."""
        if not self.covariance.size:
            return {"unused": list(self.unused), "points": []}
        S = self.similarity
        return {
            "similarity": {"rotation": [_vec(row, 12) for row in S.rotation], "translation": _vec(S.translation, 6),
                           "scale": round(float(S.scale), 12)},
            "centroid": _vec(self.centroid, 6),
            "std": {"rotation_urad": round(self.rotation_std_rad * 1e6, 3),
                    "translation_mm": round(self.translation_std_mm, 6),
                    "scale_ppm": None if self.scale_std is None else round(self.scale_std * 1e6, 3)},
            "unused": list(self.unused),
            "points": [r.to_doc() for r in self.residuals],
        }


@dataclass(frozen=True)
class ClassStats:
    """Fit of one observation class (``markers``, ``markers:<kind>`` or ``edges``).

    ``variance_factor`` is the estimated ``sigma0**2`` of the class with the
    weights as given (1 = the stated noise is right). With variance component
    estimation, ``weight_scale`` is what the weights were divided by.
    """

    count: int
    dof: int
    chi2: float
    redundancy: float
    variance_factor: float
    weight_scale: float


@dataclass(frozen=True)
class ScanDiagnostics:
    """Per-scan result. Lengths in mm, angles in rad, at ``center``."""

    scan: str
    fixed: bool
    hops: int
    center: np.ndarray
    displacement: np.ndarray
    rotation_rad: float
    translation_std_max_mm: float
    translation_weak_direction: np.ndarray
    rotation_std_max_rad: float


@dataclass(frozen=True)
class EdgeResidual:
    source: str
    target: str
    residual: np.ndarray  # (omega, t) about the adjustment origin
    chi2: float
    dof: int
    test: OutlierTest | None = None  # Baarda's test of the edge's 6 numbers (None: nothing else checks it)

    def to_doc(self) -> dict:
        """Its part of the edge's entry in transforms.json."""
        return {"chi2": round(float(self.chi2), 4), "dof": int(self.dof), "test": _test_doc(self.test)}


@dataclass(frozen=True)
class ObservationResidual:
    """``sigma_mm``: the isotropic sigma; for an anisotropic sticker the rms per
    coordinate of ``sigma_normal_mm`` / ``sigma_tangent_mm`` it was weighted
    with. ``normal``: the sticker's normal, registered."""

    scan: str
    marker: str
    residual_mm: np.ndarray  # registered observation - estimated marker
    sigma_mm: float
    kind: str = "cone"
    normal: np.ndarray | None = None
    sigma_normal_mm: float | None = None
    sigma_tangent_mm: float | None = None
    test: OutlierTest | None = None  # None: nothing else checks it (a marker seen once)

    @property
    def residual_normal_mm(self) -> float | None:
        return None if self.normal is None else float(self.residual_mm @ self.normal)

    @property
    def residual_tangent_mm(self) -> float | None:
        if self.normal is None:
            return None
        return float(np.linalg.norm(self.residual_mm - (self.residual_mm @ self.normal) * self.normal))

    @property
    def normalized(self) -> float:
        if self.sigma_normal_mm is not None:
            return float(np.hypot(self.residual_normal_mm / self.sigma_normal_mm,
                                  self.residual_tangent_mm / self.sigma_tangent_mm))
        return float(np.linalg.norm(self.residual_mm) / self.sigma_mm)

    def to_doc(self) -> dict:
        """As saved in transforms.json's observations."""
        d = {"scan": self.scan, "marker": self.marker, "kind": self.kind, "residual_mm": _vec(self.residual_mm, 5),
             "sigma_mm": float(self.sigma_mm), "normalized": round(self.normalized, 3), "test": _test_doc(self.test)}
        if self.sigma_normal_mm is not None:
            d.update(normal=_vec(self.normal, 6), sigma_normal_mm=float(self.sigma_normal_mm),
                     sigma_tangent_mm=float(self.sigma_tangent_mm),
                     residual_normal_mm=round(float(self.residual_normal_mm), 5),
                     residual_tangent_mm=round(float(self.residual_tangent_mm), 5))
        return d


@dataclass
class Adjustment:
    transforms: dict[str, np.ndarray]
    markers: dict[str, np.ndarray]
    origin: np.ndarray
    iterations: int
    converged: bool
    sigma0_sq: float
    classes: dict[str, ClassStats]
    scans: dict[str, ScanDiagnostics]
    edges: list[EdgeResidual] = field(default_factory=list)
    observations: list[ObservationResidual] = field(default_factory=list)
    photogrammetry: PhotoResult | None = None
    covariance: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    scan_columns: dict[str, int] = field(default_factory=dict)
    marker_columns: dict[str, int] = field(default_factory=dict)
    # the solution in the frames it was solved in and its observations (for the exact leave-one-out test)
    solution: obs_mod.Solution | None = field(default=None, repr=False, compare=False)
    kinds: list = field(default_factory=list, repr=False, compare=False)
    # Cov(unknowns, photogrammetry points as given): rows as ``covariance``, columns 3 per point of
    # ``photo_names`` (photogrammetry frame); ``photo_covariance``: those points' covariance as weighted
    # (the given one over the class's weight scale). Empty without photogrammetry.
    photo_cross: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)), repr=False, compare=False)
    photo_names: tuple = ()
    photo_covariance: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)), repr=False, compare=False)
    cone_shifts: dict[str, dict] = field(default_factory=dict)
    device_positions: dict[str, str] = field(default_factory=dict)

    def scan_covariance(self, scan: str) -> np.ndarray:
        """6×6 covariance of the scan's correction twist about :attr:`origin`."""
        if scan not in self.scan_columns:
            return np.zeros((6, 6))
        k = self.scan_columns[scan]
        return self.covariance[k : k + 6, k : k + 6].copy()

    def point_covariance(self, scan: str, xyz) -> np.ndarray:
        """3×3 covariance of ``transforms[scan] @ xyz`` (``xyz`` in the scan's exported frame).

        From the inverse normal matrix with the weights as used: the
        posterior covariance after variance component estimation, otherwise
        the a-priori one (multiply by :attr:`sigma0_sq` for the posterior).
        Fixed scans give zeros.
        """
        if scan not in self.scan_columns:
            return np.zeros((3, 3))
        T = self.transforms[scan]
        y = transform_point(T, np.asarray(xyz, dtype=np.float64))
        J = np.hstack([-skew(y - self.origin), np.eye(3)])
        return J @ self.scan_covariance(scan) @ J.T


def point_to_plane_information(
    points,
    normals,
    sigma_mm: float,
    origin=(0.0, 0.0, 0.0),
) -> np.ndarray:
    """6×6 information of point-to-plane correspondences about ``origin``.

    Row per correspondence ``[((p - o) × n)^T, n^T] / sigma``: only the normal
    direction is constrained. ``points`` are the (aligned) source points,
    ``normals`` the target normals. Correlated neighbours make this
    over-confident; thin the points (e.g. voxel) before calling.
    """
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3) - np.asarray(origin, dtype=np.float64)
    N = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    if P.shape != N.shape:
        raise ValueError("points and normals must have the same shape")
    if not (np.isfinite(sigma_mm) and sigma_mm > 0):
        raise ValueError("sigma_mm must be a positive number")
    J = np.hstack([np.cross(P, N), N])
    return (J.T @ J) / float(sigma_mm) ** 2


def adjust(
    scans: ScanSet,
    markers: MarkerSet | None = None,
    edges: Sequence[PairEdge] = (),
    *,
    default_sigma_mm: float | None = None,
    centers: Mapping[str, Sequence[float]] | None = None,
    origin: Sequence[float] | None = None,
    variance_components: bool = False,
    fixed_variance: Sequence[str] = (),
    photogrammetry: PhotoObservations | None = None,
    photogrammetry_datum: bool = False,
    initial_weights: Mapping[str, float] | None = None,
    initial_transforms: Mapping[str, np.ndarray] | None = None,
    cone_position_shifts: bool = False,
    shift_positions: Sequence[str] | None = None,
    max_iterations: int = 50,
    tol: float = 1e-9,
) -> Adjustment:
    """Solve scan corrections and marker positions; see the module docstring.

    ``fixed_variance``: class keys (e.g. ``"markers:sticker"``) whose weights
    variance component estimation leaves as given; useful when a class has
    too few observations for its factor to be estimated. A key holds its
    sub-classes too (``"markers:sticker"`` holds ``…:normal`` and
    ``…:tangent``; either can be held alone; ``"markers"`` holds the cones only;
    ``"photogrammetry"`` the photogrammetry points).

    ``photogrammetry``: photogrammetry points of stickers (see
    :class:`PhotoObservations`); points of stickers no enabled scan observes
    are left out (:attr:`PhotoResult.unused`).

    ``photogrammetry_datum``: the frame is the photogrammetry's: no scan is fixed (their ``fixed``
    flags are ignored) and the similarity photogrammetry → common frame is held at the identity
    (its scale must be held). The adjustment is solved with the similarity held at
    ``photogrammetry.initial`` (a rigid motion near photogrammetry → exported frames, so the
    scans stay near their exported frames while solving) and the result is then moved by its
    inverse: every scan, marker and covariance is in the photogrammetry frame. The scans'
    relative positions and their covariance are those of any other minimal datum.

    Every marker observation, photogrammetry point and edge gets a leave-one-out test
    (:class:`OutlierTest`).

    ``initial_weights``: variance component estimation starts from these weight scales (by class
    key; e.g. another adjustment's ``weight_scale``) instead of 1: the same result, sooner.
    ``initial_transforms``: the scans start there (exported → common frame, e.g. another adjustment's
    transforms) instead of the identity; not with ``photogrammetry_datum`` (it solves in another frame).

    Disabled scans, and observations / edges touching them, are left out.
    Raises ``ValueError`` when no enabled scan is fixed (without ``photogrammetry_datum``), a
    scan is not linked to a fixed scan (to the photogrammetry), or the data leave some unknown
    undetermined.

    Every kind of observation is handled through :mod:`cloudet.register.adjustment_observations`.
    """
    enabled, known, fixed = _datum_scans(scans, photogrammetry_datum)
    position_of = scans.position_representatives()
    poses = list(dict.fromkeys(position_of.values()))
    fixed_poses = list(dict.fromkeys(position_of[s] for s in fixed))
    edges = [e for e in edges if position_of.get(e.source, e.source) != position_of.get(e.target, e.target)]
    observations = obs_mod.build(known, set(enabled), markers=markers, edges=edges, photogrammetry=photogrammetry,
                                 default_sigma_mm=default_sigma_mm, photogrammetry_datum=photogrammetry_datum)
    sighted = [s for o in observations for s in o.sightings()]  # (scan, marker, x)
    class_keys = obs_mod.class_order(c for o in observations for c, _n, _d in o.classes())
    parent = {sub: up for o in observations for sub, up in o.parents().items()}  # a sub-class → the class it splits
    hops = _linked(enabled, fixed_poses, sighted, observations, photogrammetry_datum, position_of)

    centers_xyz = _centers(enabled, sighted, centers)
    if origin is None:
        pts = [c for c in centers_xyz.values() if c is not None]
        o = np.mean(pts, axis=0) if pts else np.zeros(3)
    else:
        o = np.asarray(origin, dtype=np.float64)
    free, pose_col, marker_names, marker_col, n, extra_names = _unknowns(poses, fixed_poses, sighted, observations, o)
    scan_col = {s: pose_col[p] for s, p in position_of.items() if p in pose_col}
    T, X = _start(enabled, free, marker_names, sighted, o,
                  None if photogrammetry_datum else initial_transforms, position_of)

    shift_columns = {}
    if cone_position_shifts:
        eligible = set(shift_positions) if shift_positions is not None else _cone_shift_positions(observations, position_of)
        shift_columns = {p: n + 3 * i for i, p in enumerate(p for p in poses if p in eligible)}
        extra_names += [f"{p} cone shift {axis}" for p in shift_columns for axis in "xyz"]

    held = {c for c in class_keys if c in fixed_variance or parent.get(c) in fixed_variance}
    scale = {c: float((initial_weights or {}).get(c, 1.0)) if variance_components and c not in held else 1.0
             for c in class_keys}
    sol = obs_mod.Solution(o, T, X, scan_col, marker_col, scale, n + 3 * len(shift_columns),
                           position_of=position_of, cone_shift_columns=shift_columns,
                           cone_shifts={p: np.zeros(3) for p in shift_columns})
    try:
        iterations, converged, stats, Ninv = _solve(
            observations, sol, class_keys, held, variance_components=variance_components,
            max_iterations=max_iterations, tol=tol, names=(free, marker_names, extra_names),
            vce_rounds=60 if shift_columns else 20, vce_tol=1e-6 if shift_columns else 1e-3)
    except UndeterminedScans as error:
        raise UndeterminedScans(str(error), [s for s in enabled if position_of[s] in error.scans]) from error
    sol.Ninv = Ninv

    total_chi = sum(s.chi2 for s in stats.values())
    total_red = sum(s.redundancy for s in stats.values())
    sigma0_sq = total_chi / total_red if total_red > 1e-9 else float("nan")
    transforms = {s: pose_from_shifted_frames(T[s], o) for s in enabled}
    marker_xyz = {m: X[m] + o for m in marker_names}
    scan_diag = {s: _scan_diagnostics(s, transforms[s], centers_xyz.get(s), o, scan_col, Ninv,
                                     position_of[s] in fixed_poses, hops[s])
                 for s in enabled}

    # the photogrammetry frame: solved with the similarity held at G (photogrammetry → solving frame);
    # every result is moved by G⁻¹ (a rotation of the covariance about the moved origin)
    G = next((g for g in (getattr(ob, "datum_motion", lambda _o: None)(o) for ob in observations) if g is not None),
             None)
    Rg = np.eye(3) if G is None else G[:3, :3]
    G_inv = np.eye(4) if G is None else inverse_transform(G)
    ctx = {"observations": [], "edges": [], "photogrammetry": None,
           "normals": [nm for ob in observations for nm in ob.normals(sol)]}
    for ob in observations:
        lin = ob.linearize(sol) if ob.classes() else None
        tests = obs_mod.quick_tests(lin, Ninv) if lin is not None else []
        ob.report(sol, tests, Rg, ctx)
    photo_cross, photo_names, photo_cov = _photo_cross(observations, sol, Ninv)
    shifts = _cone_shift_statistics(sol, scans)
    # The leading block of the joint inverse is the covariance after marginalising b.
    Ninv = Ninv[:n, :n]
    photo_cross = photo_cross[:n]
    if G is not None:
        if photo_cross.size:
            photo_cross = _turned_rows(photo_cross, Rg, scan_col, marker_col)
        transforms = {s: G_inv @ Ts for s, Ts in transforms.items()}
        marker_xyz = {m: transform_point(G_inv, xm) for m, xm in marker_xyz.items()}
        scan_diag = {s: replace(d, translation_weak_direction=Rg.T @ d.translation_weak_direction)
                     for s, d in scan_diag.items()}
        Ninv = _turned_covariance(Ninv, Rg, scan_col, marker_col)

    return Adjustment(
        transforms=transforms,
        markers=marker_xyz,
        origin=transform_point(G_inv, o),
        iterations=iterations,
        converged=converged,
        sigma0_sq=sigma0_sq,
        classes={c: st for c, st in stats.items() if st.count > 0},  # only the kinds observed
        scans=scan_diag,
        edges=ctx["edges"],
        observations=ctx["observations"],
        photogrammetry=ctx["photogrammetry"],
        covariance=Ninv,
        scan_columns=dict(scan_col),
        marker_columns=dict(marker_col),
        solution=sol,
        kinds=observations,
        photo_cross=photo_cross,
        photo_names=photo_names,
        photo_covariance=photo_cov,
        cone_shifts=shifts,
        device_positions=scans.position_bindings(),
    )


def _cone_shift_positions(observations, position_of):
    cones, stickers, photo = {}, {}, set()
    tied = set()
    for ob in observations:
        if isinstance(ob, obs_mod.MarkerObservation):
            table = cones if ob.kind == DEFAULT_CLASS else stickers if ob.kind == STICKER_CLASS else None
            if table is not None:
                table.setdefault(ob.marker, set()).add(position_of[ob.scan])
        elif isinstance(ob, obs_mod.EdgeObservation):
            tied.update((position_of[ob.source], position_of[ob.target]))
        elif isinstance(ob, obs_mod.PhotogrammetryObservations):
            photo.update(ob.markers)
    for name, positions in stickers.items():
        if len(positions) > 1 or name in photo:
            tied.update(positions)
    return {p for p in tied if sum(p in group for group in cones.values() if len(group) > 1) >= 6}


def _cone_shift_statistics(sol, scans):
    if not sol.cone_shift_columns:
        return {}
    from scipy.stats import chi2

    result = {}
    for p, col in sol.cone_shift_columns.items():
        b = sol.cone_shifts[p]
        cov = sol.Ninv[col:col + 3, col:col + 3].copy()
        magnitude = float(np.linalg.norm(b))
        sigma = float(np.sqrt(max(0.0, b @ cov @ b)) / magnitude) if magnitude else None
        result[p] = {"position": scans.position_name(scans.get(p).position_key) or p, "scans": [s for s, rep in sol.position_of.items() if rep == p],
                     "b_mm": b.tolist(), "covariance_mm2": cov.tolist(), "magnitude_mm": magnitude,
                     "direction_sigma_mm": sigma, "p": float(chi2.sf(b @ np.linalg.solve(cov, b), 3))}
    return result


def _photo_cross(observations, sol, Ninv):
    """Cov(unknowns, the photogrammetry points as given) (D71): the solution moves with a point y as
    dx/dy = −N⁻¹ Jᵀ W ∂r/∂y, ∂r/∂y = s R per point; with W = scale (s² R C Rᵀ)⁻¹ and the points'
    covariance C / scale (as weighted), dx/dy · C/scale = −N⁻¹ Jᵀ blockdiag(R / s). Returns (n × 3k, the
    points' names, their covariance as weighted)."""
    ob = next((o for o in observations if isinstance(o, obs_mod.PhotogrammetryObservations) and o.k), None)
    if ob is None or not Ninv.size:
        return np.zeros((0, 0)), (), np.zeros((0, 0))
    lin = ob.linearize(sol)
    M = np.kron(np.eye(ob.k), ob.R / ob.s)
    cross = -Ninv[:, lin.cols] @ lin.J.T @ M
    return cross, tuple(ob.names), ob.C / sol.scale[obs_mod.PHOTO]


def _turned_rows(X, Rg, scan_col, marker_col):
    """``X``'s rows of each scan's twist and each marker's correction turned by Rgᵀ (as the covariance)."""
    A = np.zeros((X.shape[0], X.shape[0]))
    for c in scan_col.values():
        A[c : c + 3, c : c + 3] = A[c + 3 : c + 6, c + 3 : c + 6] = Rg.T
    for c in marker_col.values():
        A[c : c + 3, c : c + 3] = Rg.T
    return A @ X


def _datum_scans(scans: ScanSet, photogrammetry_datum: bool) -> tuple[list[str], set[str], list[str]]:
    """The enabled scans, every scan's id, and the fixed scans (none when the photogrammetry holds the
    frame: an observation holds it, which ``build`` checks)."""
    enabled = [s.id for s in scans.enabled()]
    known = {s.id for s in scans.scans}
    fixed = [s.id for s in scans.enabled() if s.fixed]
    if not enabled:
        raise ValueError("no enabled scans")
    if photogrammetry_datum:
        fixed = []
    elif not fixed:
        raise ValueError("no enabled scan is fixed; the reference frame is undefined")
    return enabled, known, fixed


def _linked(enabled, fixed, sighted, observations, photogrammetry_datum: bool, position_of) -> dict[str, int]:
    """Each scan's hops to the datum (a fixed scan, or the photogrammetry); raises when one is not linked."""
    by_marker: dict[str, set[str]] = {}
    for s, m, _x in sighted:
        by_marker.setdefault(m, set()).add(position_of[s])
    hops = _hops(list(dict.fromkeys(position_of.values())), fixed, by_marker, observations,
                 from_photo=photogrammetry_datum, position_of=position_of)
    unlinked = [s for s in enabled if position_of[s] not in hops]
    if unlinked:
        to = "the photogrammetry" if photogrammetry_datum else "a fixed scan"
        raise UndeterminedScans(f"scans not linked to {to}: {', '.join(unlinked)}", unlinked)
    return {s: hops[position_of[s]] for s in enabled}


def _unknowns(enabled, fixed, sighted, observations, o):
    """The unknowns' columns: each free scan's twist (6), each marker's position (3), then each kind's
    own (the photogrammetry's similarity). Returns (free scans, scan columns, marker names, marker
    columns, width, the kinds' unknowns' names)."""
    free = [s for s in enabled if s not in set(fixed)]
    scan_col = {s: 6 * i for i, s in enumerate(free)}
    marker_names = list(dict.fromkeys(m for _, m, _ in sighted))
    marker_col = {m: 6 * len(free) + 3 * i for i, m in enumerate(marker_names)}
    n = 6 * len(free) + 3 * len(marker_names)
    extra_names = []
    for ob in observations:
        ob.start(o, n)
        n += ob.extra_width()
        extra_names += ob.extra_names()
    return free, scan_col, marker_names, marker_col, n, extra_names


def _start(enabled, free, marker_names, sighted, o, initial_transforms, position_of):
    """The starting poses (the identity, or ``initial_transforms`` for the free scans) in the frames
    shifted to ``o``, and each marker where its observations put it from those poses."""
    T = {s: np.eye(4) for s in enabled}
    for s in free if initial_transforms is not None else ():  # the fixed scans stay at the identity
        if s in initial_transforms:
            T[s] = pose_in_shifted_frames(np.asarray(initial_transforms[s], dtype=np.float64), o)
    T.update({s: T[p] for s, p in position_of.items() if s != p})
    X = {m: np.mean([transform_point(T[ss], x - o) for ss, mm, x in sighted if mm == m], axis=0)
         for m in marker_names}
    return T, X


def _solve(observations, sol, class_keys, held, *, variance_components, max_iterations, tol, names,
           vce_rounds=20, vce_tol=1e-3):
    """Gauss–Newton to convergence; with ``variance_components`` the classes' weights are re-estimated
    (except the ``held`` ones) and solved again, up to 20 rounds. Moves ``sol``'s poses and markers.
    Returns (iterations, converged, each class's statistics, the inverse normal matrix)."""
    n, T, X = sol.n, sol.T, sol.X
    counts = {c: 0 for c in class_keys}
    dofs = {c: 0 for c in class_keys}
    for ob in observations:
        for c, count, dof in ob.classes():
            counts[c] += count
            dofs[c] += dof
    iterations, converged = 0, False
    stats: dict[str, ClassStats] = {}
    Ninv = np.zeros((n, n))
    poses = {s: sol.scan_col[s] for s in names[0]}
    aliases = {s: p for s, p in sol.position_of.items() if s != p}
    rounds = vce_rounds if variance_components else 1
    for round_index in range(rounds):
        converged = n == 0
        for _ in range(max_iterations if n else 0):
            iterations += 1
            N, b, _, _ = _normal_equations(n, observations, sol)
            if iterations == 1:  # the structure, not the weights, decides it: scaling the classes keeps it
                _check_singular(N, *names)
            delta = np.linalg.solve(N, -b)
            for s, c in poses.items():
                T[s] = twist_retract(delta[c : c + 6]) @ T[s]
            T.update({s: T[p] for s, p in aliases.items()})
            for p, c in sol.cone_shift_columns.items():
                sol.cone_shifts[p] += delta[c : c + 3]
            for m, c in sol.marker_col.items():
                X[m] = X[m] + delta[c : c + 3]
            for ob in observations:
                ob.update(delta)
            if float(np.max(np.abs(delta))) < tol:
                converged = True
                break

        N, b, Nc, chi = _normal_equations(n, observations, sol)
        Ninv = np.linalg.inv(N) if n else np.zeros((0, 0))
        factors = {}
        for c in class_keys:
            red = dofs[c] - float(np.trace(Ninv @ Nc[c])) if n else float(dofs[c])
            vf = chi[c] / red if red > 1e-9 else float("nan")
            factors[c] = vf
            stats[c] = ClassStats(count=counts[c], dof=dofs[c], chi2=chi[c], redundancy=red,
                                  variance_factor=vf / sol.scale[c] if np.isfinite(vf) else vf,
                                  weight_scale=sol.scale[c])
        if not variance_components or not converged:
            break
        update = {key: factor for key, factor in factors.items()
                  if key not in held and np.isfinite(factor) and factor > 0 and stats[key].redundancy > 0.5}
        if round_index == rounds - 1 or all(abs(factor - 1.0) <= vce_tol for factor in update.values()):
            break
        for key, factor in update.items():
            sol.scale[key] /= factor
    return iterations, converged, stats, Ninv


def _scan_diagnostics(s, Ts, centre, o, scan_col, Ninv, fixed: bool, hops: int) -> ScanDiagnostics:
    """How far scan ``s`` moved at its centre, and its weakest translation and rotation (1σ)."""
    c = o if centre is None else centre
    disp = transform_point(Ts, c) - c  # the photogrammetry frame: in the solving frame (without the move)
    rot = float(np.linalg.norm(so3_log(Ts[:3, :3])))
    t_std, t_dir, r_std = 0.0, np.zeros(3), 0.0
    if s in scan_col:
        k = scan_col[s]
        A = np.eye(6)
        A[3:, :3] = -skew(c - o)
        Qc = A @ Ninv[k : k + 6, k : k + 6] @ A.T  # the twist about the scan's centre
        wt, vt = np.linalg.eigh(Qc[3:, 3:])
        wr = np.linalg.eigvalsh(Qc[:3, :3])
        t_std, t_dir, r_std = float(np.sqrt(max(wt[-1], 0.0))), vt[:, -1], float(np.sqrt(max(wr[-1], 0.0)))
    return ScanDiagnostics(scan=s, fixed=fixed, hops=hops, center=np.asarray(c, dtype=np.float64),
                           displacement=disp, rotation_rad=rot, translation_std_max_mm=t_std,
                           translation_weak_direction=t_dir, rotation_std_max_rad=r_std)


def _turned_covariance(Ninv, Rg, scan_col, marker_col):
    """The covariance with each scan's twist and each marker's correction turned by Rgᵀ."""
    A = np.zeros(Ninv.shape)
    for c in scan_col.values():
        A[c : c + 3, c : c + 3] = A[c + 3 : c + 6, c + 3 : c + 6] = Rg.T
    for c in marker_col.values():
        A[c : c + 3, c : c + 3] = Rg.T
    return A @ Ninv @ A.T


def _normal_equations(n, observations, sol):
    """N, b, N per class and χ² per class at the solution ``sol``, from every observation's
    :meth:`~cloudet.register.adjustment_observations.MarkerObservation.linearize`."""
    N = np.zeros((n, n))
    b = np.zeros(n)
    Nc = {c: np.zeros((n, n)) for c in sol.scale}
    chi = {c: 0.0 for c in sol.scale}
    for ob in observations:
        if not ob.classes():
            continue
        lin = ob.linearize(sol)
        if not lin.cols:
            for cls, W in lin.weights:
                chi[cls] += float(lin.r @ W @ lin.r)
            continue
        ix = np.ix_(lin.cols, lin.cols)
        for cls, W in lin.weights:
            JW = lin.J.T @ W
            blk = JW @ lin.J
            N[ix] += blk
            Nc[cls][ix] += blk
            b[lin.cols] += JW @ lin.r
            chi[cls] += float(lin.r @ W @ lin.r)
    return N, b, Nc, chi


def _check_singular(N, free, marker_names, extra_names=()):
    if N.size == 0:
        return
    d = np.diag(N)
    names = [f"{s}[{k}]" for s in free for k in ("rx", "ry", "rz", "tx", "ty", "tz")]
    names += [f"marker {m}[{k}]" for m in marker_names for k in "xyz"]
    names += list(extra_names)
    zero = np.flatnonzero(d <= 0)
    if zero.size:
        message = f"unknowns with no observation: {', '.join(names[i] for i in zero)}"
        weak = list(dict.fromkeys(free[i // 6] for i in zero if i < 6 * len(free)))
        if weak:
            raise UndeterminedScans(message, weak)
        raise ValueError(message)
    D = 1.0 / np.sqrt(d)
    Ns = N * D[:, None] * D[None, :]
    w, v = np.linalg.eigh(Ns)
    if w[0] < _SINGULAR_REL * w[-1]:
        null = np.abs(v[:, 0])
        idx = np.flatnonzero(null > 0.3 * null.max())
        message = ("the data leave some unknowns undetermined (e.g. a scan linked only by "
                   "collinear markers or by parallel planes): " + ", ".join(names[i] for i in idx))
        weak = list(dict.fromkeys(free[i // 6] for i in idx if i < 6 * len(free)))
        if weak:
            raise UndeterminedScans(message, weak)
        raise ValueError(message)


def _hops(enabled, fixed, by_marker, observations, *, from_photo: bool = False, position_of=None) -> dict[str, int]:
    """Links from the reference to each scan: scans seeing one marker are linked, and so are the scans
    an observation ties (an edge's two, the photogrammetry's sticker scans)."""
    adj: dict[str, set[str]] = {s: set() for s in enabled}
    groups = list(by_marker.values())
    for ob in observations:
        groups += [{position_of.get(s, s) if position_of else s for s in group} for group in ob.ties(by_marker)]
    for group in groups:
        for a in group:
            adj[a] |= group - {a}
    hops = {s: 0 for s in fixed}
    if from_photo:  # the photogrammetry frame: the scans an observation anchors to it are one link from it
        anchored = set().union(*(ob.datum_scans(by_marker) for ob in observations)) if observations else set()
        hops = {s: 1 for s in enabled if s in anchored}
    q = deque(hops)
    while q:
        a = q.popleft()
        for b in adj[a]:
            if b not in hops:
                hops[b] = hops[a] + 1
                q.append(b)
    return hops


def _centers(enabled, sighted, centers) -> dict[str, np.ndarray | None]:
    out: dict[str, np.ndarray | None] = {}
    for s in enabled:
        if centers is not None and s in centers:
            out[s] = np.asarray(centers[s], dtype=np.float64)
            continue
        pts = [x for ss, _, x in sighted if ss == s]
        out[s] = np.mean(pts, axis=0) if pts else None
    return out
