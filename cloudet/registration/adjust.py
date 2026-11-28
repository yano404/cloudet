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

Diagnostics follow ``design notes``: per-class normalized residuals and variance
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

from cloudet.registration.markers import DEFAULT_CLASS, MarkerSet
from cloudet.registration.photogrammetry import Similarity
from cloudet.registration.scans import ScanSet
from cloudet.registration.se3 import (
    shift_information,
    skew,
    so3_exp,
    so3_log,
    translate,
    twist_retract,
)

__all__ = [
    "Adjustment",
    "ClassStats",
    "EdgeResidual",
    "edge_prediction_test",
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

MARKERS = "markers"
EDGES = "edges"
PHOTO = "photogrammetry"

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
SUSPECT_P = 0.01
STRONG_P = 0.001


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


def marker_class_key(kind: str) -> str:
    """Key in :attr:`Adjustment.classes` for marker class ``kind``.

    Cones (the default class) keep the key ``"markers"``; other classes are
    ``"markers:<kind>"`` (e.g. ``"markers:sticker"``).
    """
    return MARKERS if kind == DEFAULT_CLASS else f"{MARKERS}:{kind}"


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
        y = T[:3, :3] @ np.asarray(xyz, dtype=np.float64) + T[:3, 3]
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


def _conj(T, o) -> np.ndarray:
    """Express exported-frame ``T`` in the frame shifted by ``-o``."""
    return translate(-o) @ T @ translate(o)


def _unconj(T, o) -> np.ndarray:
    return translate(o) @ T @ translate(-o)


def _edge_error(Ti, Tij, Tj) -> np.ndarray:
    """The edge's residual twist: ``Tj⁻¹ Ti`` (where the source lies in the target's frame) against
    ``Tij``, in the target's exported frame, where its information is given. A motion of every scan
    together leaves it as it is (the reference frame does not weigh the edges)."""
    E = np.linalg.inv(Tj) @ Ti @ np.linalg.inv(Tij)
    return np.concatenate([so3_log(E[:3, :3]), E[:3, 3]])


def _adjoint(M) -> np.ndarray:
    """6×6 adjoint of transform M on twists (omega, t): the twist of ``M exp(xi) M⁻¹``."""
    R, p = M[:3, :3], M[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = A[3:, 3:] = R
    A[3:, :3] = skew(p) @ R
    return A


def _block_rank(H) -> int:
    w = np.linalg.eigvalsh(H)
    top = float(w.max()) if w.size else 0.0
    return int(np.sum(w > top * 1e-9)) if top > 0 else 0


def _rank(H) -> int:
    """Rank of a twist information matrix, independent of its origin.

    Counted as translation block + rotation after eliminating translation;
    both are unchanged by :func:`shift_information`, unlike the eigenvalue
    spread of the full matrix far from the data.
    """
    Hrr, Hrt, Htt = H[:3, :3], H[:3, 3:], H[3:, 3:]
    schur = Hrr - Hrt @ np.linalg.pinv(Htt, rcond=1e-9, hermitian=True) @ Hrt.T
    return _block_rank(Htt) + _block_rank(0.5 * (schur + schur.T))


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

    Every marker observation and photogrammetry point gets a leave-one-out test
    (:class:`OutlierTest`).

    ``initial_weights``: variance component estimation starts from these weight scales (by class
    key; e.g. another adjustment's ``weight_scale``) instead of 1: the same result, sooner.
    ``initial_transforms``: the scans start there (exported → common frame, e.g. another adjustment's
    transforms) instead of the identity; not with ``photogrammetry_datum`` (it solves in another frame).

    Disabled scans, and observations / edges touching them, are left out.
    Raises ``ValueError`` when no enabled scan is fixed (without ``photogrammetry_datum``), a
    scan is not linked to a fixed scan (to the photogrammetry), or the data leave some unknown
    undetermined.
    """
    enabled = [s.id for s in scans.enabled()]
    known = {s.id for s in scans.scans}
    fixed = [s.id for s in scans.enabled() if s.fixed]
    if not enabled:
        raise ValueError("no enabled scans")
    if photogrammetry_datum:
        if photogrammetry is None:
            raise ValueError("the photogrammetry frame needs photogrammetry points matched to stickers")
        if not photogrammetry.fixed_scale:
            raise ValueError("the photogrammetry frame needs the photogrammetry scale held at 1")
        fixed = []
    elif not fixed:
        raise ValueError("no enabled scan is fixed; the reference frame is undefined")
    in_use = set(enabled)

    obs = []
    obs_kind = []
    obs_dir = []  # None (isotropic) or (unit normal in the scan's frame, sigma_n, sigma_t)
    if markers is not None:
        for o in markers.used():
            if o.scan not in known:
                raise ValueError(f"marker {o.marker!r}: unknown scan {o.scan!r}")
            if o.scan not in in_use:
                continue
            aniso = o.normal is not None and o.sigma_n_mm is not None
            sigma = markers.sigma_of(o)
            if sigma is None:
                sigma = default_sigma_mm
            if aniso:  # the sigma it is weighted with, per coordinate (sigma_mm is not used)
                sigma = float(np.sqrt((o.sigma_n_mm**2 + 2 * o.sigma_t_mm**2) / 3))
            if sigma is None:
                raise ValueError(
                    f"{o.scan}/{o.marker}: no sigma_mm (set it in markers.json or pass default_sigma_mm)"
                )
            obs.append((o.scan, o.marker, np.asarray(o.xyz, dtype=np.float64), float(sigma)))
            obs_kind.append(o.kind)
            obs_dir.append((np.asarray(o.normal, dtype=np.float64), float(o.sigma_n_mm), float(o.sigma_t_mm))
                           if aniso else None)
    # the variance class of each observation part: (class, dimension)
    obs_parts = [
        [(marker_class_key(k), 3)] if d is None
        else [(f"{marker_class_key(k)}:normal", 1), (f"{marker_class_key(k)}:tangent", 2)]
        for k, d in zip(obs_kind, obs_dir)
    ]
    obs_cls = [c for parts in obs_parts for c, _ in parts]
    observed = {m for _, m, _, _ in obs}
    ph = None
    ph_unused: list[str] = []
    if photogrammetry is not None:
        keep = [i for i, m in enumerate(photogrammetry.markers) if m in observed]
        ph_unused = [photogrammetry.names[i] for i in range(len(photogrammetry.names)) if i not in set(keep)]
        if keep:
            rows = np.array([3 * i + k for i in keep for k in range(3)])
            P = photogrammetry.xyz[keep]
            C = photogrammetry.covariance[np.ix_(rows, rows)]
            ph = {"names": [photogrammetry.names[i] for i in keep], "markers": [photogrammetry.markers[i] for i in keep],
                  "centroid": P.mean(axis=0), "P": P - P.mean(axis=0), "C": C, "W": np.linalg.inv(C),
                  "width": 0 if photogrammetry_datum else 6 if photogrammetry.fixed_scale else 7,
                  "init": photogrammetry.initial, "fixed_scale": photogrammetry.fixed_scale}
    if photogrammetry_datum and ph is None:
        raise ValueError("the photogrammetry frame needs photogrammetry points on stickers the scans observe")
    class_keys = [MARKERS] + sorted(set(obs_cls) - {MARKERS}) + ([PHOTO] if ph else []) + [EDGES]
    # a sub-class and the class it splits (markers:sticker:normal -> markers:sticker)
    parent = {f"{marker_class_key(k)}:{part}": marker_class_key(k)
              for k, d in zip(obs_kind, obs_dir) if d is not None for part in ("normal", "tangent")}

    pairs = []
    for e in edges:
        for sid in (e.source, e.target):
            if sid not in known:
                raise ValueError(f"edge {e.source}->{e.target}: unknown scan {sid!r}")
        if e.source in in_use and e.target in in_use:
            pairs.append(e)

    hops = _hops(enabled, fixed, obs, pairs, () if ph is None else ph["markers"], from_photo=photogrammetry_datum)
    unlinked = [s for s in enabled if s not in hops]
    if unlinked:
        to = "the photogrammetry" if photogrammetry_datum else "a fixed scan"
        raise UndeterminedScans(f"scans not linked to {to}: {', '.join(unlinked)}", unlinked)

    centers_xyz = _centers(enabled, obs, centers)
    if origin is None:
        pts = [c for c in centers_xyz.values() if c is not None]
        o = np.mean(pts, axis=0) if pts else np.zeros(3)
    else:
        o = np.asarray(origin, dtype=np.float64)

    free = [s for s in enabled if s not in set(fixed)]
    scan_col = {s: 6 * i for i, s in enumerate(free)}
    marker_names = list(dict.fromkeys(m for _, m, _, _ in obs))
    marker_col = {m: 6 * len(free) + 3 * i for i, m in enumerate(marker_names)}
    n = 6 * len(free) + 3 * len(marker_names)
    if ph is not None:  # the similarity, about the photogrammetry centroid and the origin
        ph["col"] = n
        n += ph["width"]
        S0 = ph["init"]
        ph["R"] = np.asarray(S0.rotation, dtype=np.float64)
        ph["s"] = 1.0 if ph["fixed_scale"] else float(S0.scale)
        ph["t"] = ph["s"] * ph["R"] @ ph["centroid"] + np.asarray(S0.translation, dtype=np.float64) - o

    T = {s: np.eye(4) for s in enabled}
    if initial_transforms is not None and not photogrammetry_datum:
        for s in free:  # the fixed scans stay at the identity
            if s in initial_transforms:
                T[s] = _conj(np.asarray(initial_transforms[s], dtype=np.float64), o)
    obs_s = [(s, m, x - o, sig) for s, m, x, sig in obs]
    edges_s = [
        (
            e.source,
            e.target,
            _conj(e.transform, o),
            shift_information(e.information, e.information_origin, o),
        )
        for e in pairs
    ]
    X = {}
    for m in marker_names:  # each marker where its observations put it, moved by their scans' start
        X[m] = np.mean([T[ss][:3, :3] @ x + T[ss][:3, 3] for ss, mm, x, _ in obs_s if mm == m], axis=0)

    held = {c for c in class_keys if c in fixed_variance or parent.get(c) in fixed_variance}
    scale = {c: float((initial_weights or {}).get(c, 1.0)) if variance_components and c not in held else 1.0
             for c in class_keys}
    iterations = 0
    converged = False
    stats: dict[str, ClassStats] = {}
    Ninv = np.zeros((n, n))

    for _round in range(20 if variance_components else 1):
        converged = n == 0
        for _ in range(max_iterations if n else 0):
            iterations += 1
            N, b, _, _ = _normal_equations(
                n, T, X, obs_s, obs_parts, obs_dir, edges_s, scan_col, marker_col, scale, ph
            )
            if iterations == 1:  # the structure, not the weights, decides it: scaling the classes keeps it
                _check_singular(N, free, marker_names, ph)
            delta = np.linalg.solve(N, -b)
            for s, c in scan_col.items():
                T[s] = twist_retract(delta[c : c + 6]) @ T[s]
            for m, c in marker_col.items():
                X[m] = X[m] + delta[c : c + 3]
            if ph is not None and ph["width"]:
                c = ph["col"]
                ph["R"] = so3_exp(delta[c : c + 3]) @ ph["R"]
                ph["t"] = ph["t"] + delta[c + 3 : c + 6]
                if ph["width"] == 7:
                    ph["s"] = ph["s"] * float(np.exp(delta[c + 6]))
            if float(np.max(np.abs(delta))) < tol:
                converged = True
                break

        N, b, Nc, chi = _normal_equations(
            n, T, X, obs_s, obs_parts, obs_dir, edges_s, scan_col, marker_col, scale, ph
        )
        Ninv = np.linalg.inv(N) if n else np.zeros((0, 0))
        counts = {c: obs_cls.count(c) for c in class_keys}
        counts[EDGES] = len(edges_s)
        dofs = {c: 0 for c in class_keys}
        for parts in obs_parts:
            for c, dim in parts:
                dofs[c] += dim
        if ph is not None:
            counts[PHOTO] = len(ph["markers"])
            dofs[PHOTO] = 3 * len(ph["markers"])
        dofs[EDGES] = sum(_rank(H) for *_, H in edges_s)
        factors = {}
        for c in class_keys:
            red = dofs[c] - float(np.trace(Ninv @ Nc[c])) if n else float(dofs[c])
            vf = chi[c] / red if red > 1e-9 else float("nan")
            factors[c] = vf
            stats[c] = ClassStats(
                count=counts[c],
                dof=dofs[c],
                chi2=chi[c],
                redundancy=red,
                variance_factor=vf / scale[c] if np.isfinite(vf) else vf,
                weight_scale=scale[c],
            )
        if not variance_components:
            break
        done = True
        for c, vf in factors.items():
            if c in fixed_variance or parent.get(c) in fixed_variance:
                continue
            if np.isfinite(vf) and vf > 0 and stats[c].redundancy > 0.5:
                if abs(vf - 1.0) > 1e-3:
                    done = False
                scale[c] = scale[c] / vf
        if done:
            break

    total_chi = sum(s.chi2 for s in stats.values())
    total_red = sum(s.redundancy for s in stats.values())
    sigma0_sq = total_chi / total_red if total_red > 1e-9 else float("nan")

    transforms = {s: _unconj(T[s], o) for s in enabled}
    marker_xyz = {m: X[m] + o for m in marker_names}

    scan_diag = {}
    for s in enabled:
        Ts = transforms[s]
        c = centers_xyz.get(s)
        c = o if c is None else c
        disp = Ts[:3, :3] @ c + Ts[:3, 3] - c  # the photogrammetry frame: in the solving frame (without the move)
        rot = float(np.linalg.norm(so3_log(Ts[:3, :3])))
        if s in scan_col:
            k = scan_col[s]
            Q = Ninv[k : k + 6, k : k + 6]
            A = np.eye(6)
            A[3:, :3] = -skew(c - o)
            Qc = A @ Q @ A.T
            wt, vt = np.linalg.eigh(Qc[3:, 3:])
            wr = np.linalg.eigvalsh(Qc[:3, :3])
            t_std = float(np.sqrt(max(wt[-1], 0.0)))
            t_dir = vt[:, -1]
            r_std = float(np.sqrt(max(wr[-1], 0.0)))
        else:
            t_std, t_dir, r_std = 0.0, np.zeros(3), 0.0
        scan_diag[s] = ScanDiagnostics(
            scan=s,
            fixed=s in set(fixed),
            hops=hops[s],
            center=np.asarray(c, dtype=np.float64),
            displacement=disp,
            rotation_rad=rot,
            translation_std_max_mm=t_std,
            translation_weak_direction=t_dir,
            rotation_std_max_rad=r_std,
        )

    edge_res = []
    for (si, sj, Tij, H), tst in zip(edges_s, _edge_tests(Ninv, T, edges_s, scan_col, scale)):
        e = _edge_error(T[si], Tij, T[sj])
        edge_res.append(
            EdgeResidual(si, sj, e, float(e @ (scale[EDGES] * H) @ e), _rank(H), tst)
        )
    obs_tests = _observation_tests(Ninv, T, X, obs_s, obs_parts, obs_dir, scan_col, marker_col, scale)
    photo_tests = _photo_tests(Ninv, X, ph, marker_col, scale) if ph is not None else []
    # the photogrammetry frame: solved with the similarity held at G (photogrammetry → solving frame);
    # every result is moved by G⁻¹ (a rotation of the covariance about the moved origin)
    Rg = ph["R"] if photogrammetry_datum else np.eye(3)
    G_inv = np.eye(4)
    if photogrammetry_datum:
        G = np.eye(4)
        G[:3, :3], G[:3, 3] = Rg, ph["t"] + o - Rg @ ph["centroid"]
        G_inv = np.linalg.inv(G)
    o_out = G_inv[:3, :3] @ o + G_inv[:3, 3]
    obs_res = []
    for (s, m, x, sig), kind, d, tst in zip(obs_s, obs_kind, obs_dir, obs_tests):
        y = T[s][:3, :3] @ x + T[s][:3, 3]
        r = Rg.T @ (y - X[m])
        if d is None:
            obs_res.append(ObservationResidual(s, m, r, sig, kind, test=tst))
        else:
            obs_res.append(ObservationResidual(s, m, r, sig, kind, Rg.T @ T[s][:3, :3] @ d[0], d[1], d[2], test=tst))

    ph_result = None
    if ph is not None:
        normals: dict[str, list[np.ndarray]] = {}
        for (s, m, _x, _sig), d in zip(obs_s, obs_dir):
            if d is not None:
                normals.setdefault(m, []).append(T[s][:3, :3] @ d[0])
        Y = ph["s"] * ph["P"] @ ph["R"].T + ph["t"]
        C_used = _photo_covariance(ph) / scale[PHOTO]  # in the common frame, as the residuals
        residuals = []
        for i, (name, m) in enumerate(zip(ph["names"], ph["markers"])):
            nm = None
            if m in normals:
                v = np.sum(normals[m], axis=0)
                nm = Rg.T @ v / np.linalg.norm(v) if np.linalg.norm(v) > 0 else None
            residuals.append(PhotoResidual(name, m, Rg.T @ (Y[i] - X[m]),
                                           Rg.T @ C_used[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] @ Rg, nm, photo_tests[i]))
        R, sph = ph["R"], ph["s"]
        if photogrammetry_datum:  # held at the identity: known exactly
            sim, cov_sim = Similarity(np.eye(3), np.zeros(3), 1.0), np.zeros((6, 6))
        else:
            c = ph["col"]
            sim = Similarity(R, ph["t"] + o - sph * R @ ph["centroid"], sph)
            cov_sim = Ninv[c : c + ph["width"], c : c + ph["width"]].copy()
        ph_result = PhotoResult(sim, cov_sim, ph["centroid"].copy(), residuals, ph_unused)
    elif photogrammetry is not None:
        ph_result = PhotoResult(photogrammetry.initial, np.zeros((0, 0)), np.zeros(3), [], ph_unused)

    if photogrammetry_datum:
        transforms = {s: G_inv @ Ts for s, Ts in transforms.items()}
        marker_xyz = {m: G_inv[:3, :3] @ xm + G_inv[:3, 3] for m, xm in marker_xyz.items()}
        scan_diag = {s: replace(d, translation_weak_direction=Rg.T @ d.translation_weak_direction)
                     for s, d in scan_diag.items()}
        A = np.zeros((n, n))  # each scan's twist and each marker's correction turned by Rgᵀ
        for c in scan_col.values():
            A[c : c + 3, c : c + 3] = A[c + 3 : c + 6, c + 3 : c + 6] = Rg.T
        for c in marker_col.values():
            A[c : c + 3, c : c + 3] = Rg.T
        Ninv = A @ Ninv @ A.T

    return Adjustment(
        transforms=transforms,
        markers=marker_xyz,
        origin=o_out,
        iterations=iterations,
        converged=converged,
        sigma0_sq=sigma0_sq,
        classes={c: st for c, st in stats.items() if st.count > 0},  # only the kinds observed
        scans=scan_diag,
        edges=edge_res,
        observations=obs_res,
        photogrammetry=ph_result,
        covariance=Ninv,
        scan_columns=dict(scan_col),
        marker_columns=dict(marker_col),
    )


def _rotate_blocks(M: np.ndarray, R: np.ndarray) -> np.ndarray:
    """``B M Bᵀ`` with B = blockdiag(R, R, …): a 3N×3N matrix of N points turned by R."""
    n = M.shape[0] // 3
    T = M.reshape(n, 3, n, 3)
    return np.einsum("ab,ibjc,dc->iajd", R, T, R).reshape(M.shape)


def _photo_covariance(ph) -> np.ndarray:
    """The photogrammetry points' covariance in the common frame, where their residuals are
    (``s R p``: the covariance given in the photogrammetry frame, turned and scaled)."""
    return ph["s"] ** 2 * _rotate_blocks(ph["C"], ph["R"])


def _photo_weight(ph) -> np.ndarray:
    """The inverse of :func:`_photo_covariance` (the photogrammetry frame's weight turned into the
    common frame): an anisotropic σ weighs the residual along the photogrammetry's own axes."""
    return _rotate_blocks(ph["W"], ph["R"]) / ph["s"] ** 2


def _group_test(M: np.ndarray, v: np.ndarray, W: np.ndarray) -> OutlierTest | None:
    """Baarda's test of one observation group: ``v`` = its rows of W r, ``M`` = its block of
    W Q_vv W (Q_vv: the residuals' cofactor), ``W`` its own weight block. The directions with
    a redundancy below 1 % are not tested (nothing else checks them); None when none is left."""
    from scipy.stats import chi2 as chi2_dist

    w, U = np.linalg.eigh(W)
    S = U @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-300))) @ U.T  # W^(-1/2)
    lam, V = np.linalg.eigh(S @ M @ S)  # the redundancy numbers of its directions
    z = V.T @ (S @ v)
    ok = lam > 0.01
    if not ok.any():
        return None
    x2 = float(np.sum(z[ok] ** 2 / lam[ok]))
    dof = int(ok.sum())
    return OutlierTest(x2, dof, float(chi2_dist.sf(x2, dof)))


def _observation_tests(Ninv, T, X, obs_s, obs_parts, obs_dir, scan_col, marker_col, scale) -> list:
    """The leave-one-out test of every marker observation (:class:`OutlierTest` or None)."""
    out = []
    for (s, m, x, sig), parts, d in zip(obs_s, obs_parts, obs_dir):
        y = T[s][:3, :3] @ x + T[s][:3, 3]
        r = y - X[m]
        W = sum(Wc for _c, Wc in _observation_weights(parts, d, sig, T[s][:3, :3], scale))
        cols, blocks = [], []
        if s in scan_col:
            cols += range(scan_col[s], scan_col[s] + 6)
            blocks.append(np.hstack([-skew(y), np.eye(3)]))
        cols += range(marker_col[m], marker_col[m] + 3)
        blocks.append(-np.eye(3))
        WJ = W @ np.hstack(blocks)
        M = W - WJ @ Ninv[np.ix_(cols, cols)] @ WJ.T
        out.append(_group_test(0.5 * (M + M.T), W @ r, W))
    return out


def _edge_tests(Ninv, T, edges_s, scan_col, scale) -> list:
    """The leave-one-out test of every ICP edge (v2.3 E on edges): its 6×6 block against the rest,
    every weight kept (:class:`OutlierTest` or None)."""
    out = []
    for si, sj, Tij, H in edges_s:
        e = _edge_error(T[si], Tij, T[sj])
        W = scale[EDGES] * H
        A = _adjoint(np.linalg.inv(T[sj]))
        cols, blocks = [], []
        if si in scan_col:
            cols += range(scan_col[si], scan_col[si] + 6)
            blocks.append(A)
        if sj in scan_col:
            cols += range(scan_col[sj], scan_col[sj] + 6)
            blocks.append(-A)
        if not cols:
            out.append(None)
            continue
        WJ = W @ np.hstack(blocks)
        M = W - WJ @ Ninv[np.ix_(cols, cols)] @ WJ.T
        out.append(_group_test(0.5 * (M + M.T), W @ e, W))
    return out


def edge_prediction_test(b: Adjustment, edge: PairEdge, weight_scale: float = 1.0) -> OutlierTest | None:
    """The edge against adjustment ``b`` made without it (the exact leave-one-out test): its gap
    ``log(Tj⁻¹ Ti Tij⁻¹)`` over its covariance (``information`` / ``weight_scale``) plus the
    prediction's (J Q Jᵀ). The twist is taken about the edge's own information origin, so its
    information applies as given. Directions the edge does not observe are left out (its rank)."""
    from scipy.stats import chi2 as chi2_dist

    if edge.source not in b.transforms or edge.target not in b.transforms:
        return None
    p = np.asarray(edge.information_origin, dtype=np.float64)
    Ti, Tj = b.transforms[edge.source], b.transforms[edge.target]
    gap = _edge_error(_conj(Ti, p), _conj(edge.transform, p), _conj(Tj, p))
    H = weight_scale * edge.information
    w, U = np.linalg.eigh(0.5 * (H + H.T))
    seen = w > w.max() * 1e-12 if w.size and w.max() > 0 else np.zeros(6, dtype=bool)
    if not seen.any():
        return None
    # a common-frame correction twist about b.origin (as b.covariance's columns), seen in the target's frame about p
    A = _adjoint(translate(-p) @ np.linalg.inv(Tj) @ translate(b.origin))
    n = b.covariance.shape[0]
    J = np.zeros((6, n))
    if edge.source in b.scan_columns:
        c = b.scan_columns[edge.source]
        J[:, c : c + 6] += A
    if edge.target in b.scan_columns:
        c = b.scan_columns[edge.target]
        J[:, c : c + 6] -= A
    Us = U[:, seen]  # the observed directions
    C = np.diag(1.0 / w[seen]) + Us.T @ J @ b.covariance @ J.T @ Us
    g = Us.T @ gap
    x2 = float(g @ np.linalg.solve(C, g))
    dof = int(seen.sum())
    return OutlierTest(x2, dof, float(chi2_dist.sf(x2, dof)))


def _photo_tests(Ninv, X, ph, marker_col, scale) -> list:
    """The leave-one-out test of every photogrammetry point: its rows of the joint weight
    (correlated points allowed) against the rest."""
    k = len(ph["markers"])
    Y = ph["s"] * ph["P"] @ ph["R"].T
    r = (Y + ph["t"] - np.array([X[m] for m in ph["markers"]])).ravel()
    cols = sorted({marker_col[m] + i for m in ph["markers"] for i in range(3)})
    c0 = ph["col"]
    cols += list(range(c0, c0 + ph["width"]))
    where = {c: i for i, c in enumerate(cols)}
    J = np.zeros((3 * k, len(cols)))
    for i, m in enumerate(ph["markers"]):
        rows = slice(3 * i, 3 * i + 3)
        if ph["width"]:
            J[rows, where[c0] : where[c0] + 3] = -skew(Y[i])
            J[rows, where[c0 + 3] : where[c0 + 3] + 3] = np.eye(3)
        if ph["width"] == 7:
            J[rows, where[c0 + 6]] = Y[i]
        J[rows, where[marker_col[m]] : where[marker_col[m]] + 3] = -np.eye(3)
    W = scale[PHOTO] * _photo_weight(ph)
    WJ = W @ J
    v = W @ r
    out = []
    for i in range(k):
        rows = slice(3 * i, 3 * i + 3)
        M = W[rows, rows] - WJ[rows] @ Ninv[np.ix_(cols, cols)] @ WJ[rows].T
        out.append(_group_test(0.5 * (M + M.T), v[rows], W[rows, rows]))
    return out


def _observation_weights(parts, d, sig, R, scale):
    """``[(class, 3×3 weight)]`` of one marker observation (``R``: its scan's rotation)."""
    if d is None:
        ((cls, _),) = parts
        return [(cls, scale[cls] / sig**2 * np.eye(3))]
    nr = R @ d[0]
    P = np.outer(nr, nr)
    (cn, _), (ct, _) = parts
    return [(cn, scale[cn] / d[1] ** 2 * P), (ct, scale[ct] / d[2] ** 2 * (np.eye(3) - P))]


def _normal_equations(n, T, X, obs_s, obs_parts, obs_dir, edges_s, scan_col, marker_col, scale, ph=None):
    N = np.zeros((n, n))
    b = np.zeros(n)
    Nc = {c: np.zeros((n, n)) for c in scale}
    chi = {c: 0.0 for c in scale}

    for (s, m, x, sig), parts, d in zip(obs_s, obs_parts, obs_dir):
        y = T[s][:3, :3] @ x + T[s][:3, 3]
        r = y - X[m]
        cols, blocks = [], []
        if s in scan_col:
            cols.append(scan_col[s])
            blocks.append(np.hstack([-skew(y), np.eye(3)]))
        cols.append(marker_col[m])
        blocks.append(-np.eye(3))
        for cls, W in _observation_weights(parts, d, sig, T[s][:3, :3], scale):
            _accumulate(N, Nc[cls], b, cols, blocks, W, r)
            chi[cls] += float(r @ W @ r)

    for si, sj, Tij, H in edges_s:
        e = _edge_error(T[si], Tij, T[sj])
        W = scale[EDGES] * H
        A = _adjoint(np.linalg.inv(T[sj]))  # a scan's correction (left, common frame) seen in sj's frame
        cols, blocks = [], []
        if si in scan_col:
            cols.append(scan_col[si])
            blocks.append(A)
        if sj in scan_col:
            cols.append(scan_col[sj])
            blocks.append(-A)
        _accumulate(N, Nc[EDGES], b, cols, blocks, W, e)
        chi[EDGES] += float(e @ W @ e)

    if ph is not None:
        # all points at once: their weight is one matrix (correlations allowed)
        Y = ph["s"] * ph["P"] @ ph["R"].T
        r = (Y + ph["t"] - np.array([X[m] for m in ph["markers"]])).ravel()
        J = np.zeros((r.size, n))
        c = ph["col"]
        for i, m in enumerate(ph["markers"]):
            rows = slice(3 * i, 3 * i + 3)
            if ph["width"]:  # 0: held (the photogrammetry frame), no columns of its own
                J[rows, c : c + 3] = -skew(Y[i])
                J[rows, c + 3 : c + 6] = np.eye(3)
            if ph["width"] == 7:
                J[rows, c + 6] = Y[i]
            k = marker_col[m]
            J[rows, k : k + 3] = -np.eye(3)
        W = scale[PHOTO] * _photo_weight(ph)
        JW = J.T @ W
        blk = JW @ J
        N += blk
        Nc[PHOTO] += blk
        b += JW @ r
        chi[PHOTO] += float(r @ W @ r)

    return N, b, Nc, chi


def _accumulate(N, Nc, b, cols, blocks, W, r):
    for ca, Ja in zip(cols, blocks):
        wa = Ja.shape[1]
        b[ca : ca + wa] += Ja.T @ W @ r
        for cb, Jb in zip(cols, blocks):
            wb = Jb.shape[1]
            blk = Ja.T @ W @ Jb
            N[ca : ca + wa, cb : cb + wb] += blk
            Nc[ca : ca + wa, cb : cb + wb] += blk


def _check_singular(N, free, marker_names, ph=None):
    if N.size == 0:
        return
    d = np.diag(N)
    names = [f"{s}[{k}]" for s in free for k in ("rx", "ry", "rz", "tx", "ty", "tz")]
    names += [f"marker {m}[{k}]" for m in marker_names for k in "xyz"]
    if ph is not None:
        names += [f"photogrammetry[{k}]" for k in ("rx", "ry", "rz", "tx", "ty", "tz", "scale")[: ph["width"]]]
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


def _hops(enabled, fixed, obs, pairs, photo_markers=(), *, from_photo: bool = False) -> dict[str, int]:
    adj: dict[str, set[str]] = {s: set() for s in enabled}
    for e in pairs:
        adj[e.source].add(e.target)
        adj[e.target].add(e.source)
    by_marker: dict[str, set[str]] = {}
    for s, m, _, _ in obs:
        by_marker.setdefault(m, set()).add(s)
    groups = list(by_marker.values())
    if photo_markers:  # the photogrammetry ties every scan that sees one of its stickers
        groups.append(set().union(*(by_marker.get(m, set()) for m in photo_markers)))
    for group in groups:
        for a in group:
            adj[a] |= group - {a}
    hops = {s: 0 for s in fixed}
    if from_photo:  # the photogrammetry frame: the scans that see one of its stickers are one link from it
        hops = {s: 1 for s in enabled if any(s in by_marker.get(m, ()) for m in photo_markers)}
    q = deque(hops)
    while q:
        a = q.popleft()
        for b in adj[a]:
            if b not in hops:
                hops[b] = hops[a] + 1
                q.append(b)
    return hops


def _centers(enabled, obs, centers) -> dict[str, np.ndarray | None]:
    out: dict[str, np.ndarray | None] = {}
    for s in enabled:
        if centers is not None and s in centers:
            out[s] = np.asarray(centers[s], dtype=np.float64)
            continue
        pts = [x for ss, _, x, _ in obs if ss == s]
        out[s] = np.mean(pts, axis=0) if pts else None
    return out
