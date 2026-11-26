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
from dataclasses import dataclass, field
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
    "ObservationResidual",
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
    E = Ti @ np.linalg.inv(Tij) @ np.linalg.inv(Tj)
    return np.concatenate([so3_log(E[:3, :3]), E[:3, 3]])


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

    Disabled scans, and observations / edges touching them, are left out.
    Raises ``ValueError`` when no enabled scan is fixed, a scan is not linked
    to a fixed scan, or the data leave some unknown undetermined.
    """
    enabled = [s.id for s in scans.enabled()]
    known = {s.id for s in scans.scans}
    fixed = [s.id for s in scans.enabled() if s.fixed]
    if not enabled:
        raise ValueError("no enabled scans")
    if not fixed:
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
                  "width": 6 if photogrammetry.fixed_scale else 7, "init": photogrammetry.initial,
                  "fixed_scale": photogrammetry.fixed_scale}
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

    hops = _hops(enabled, fixed, obs, pairs, () if ph is None else ph["markers"])
    unlinked = [s for s in enabled if s not in hops]
    if unlinked:
        raise UndeterminedScans(f"scans not linked to a fixed scan: {', '.join(unlinked)}", unlinked)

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
    for m in marker_names:
        X[m] = np.mean([x for _, mm, x, _ in obs_s if mm == m], axis=0)

    scale = {c: 1.0 for c in class_keys}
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
            _check_singular(N, free, marker_names, ph)
            delta = np.linalg.solve(N, -b)
            for s, c in scan_col.items():
                T[s] = twist_retract(delta[c : c + 6]) @ T[s]
            for m, c in marker_col.items():
                X[m] = X[m] + delta[c : c + 3]
            if ph is not None:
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
        disp = Ts[:3, :3] @ c + Ts[:3, 3] - c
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
    for (si, sj, Tij, H) in edges_s:
        e = _edge_error(T[si], Tij, T[sj])
        edge_res.append(
            EdgeResidual(si, sj, e, float(e @ (scale[EDGES] * H) @ e), _rank(H))
        )
    obs_res = []
    for (s, m, x, sig), kind, d in zip(obs_s, obs_kind, obs_dir):
        y = T[s][:3, :3] @ x + T[s][:3, 3]
        if d is None:
            obs_res.append(ObservationResidual(s, m, y - X[m], sig, kind))
        else:
            obs_res.append(ObservationResidual(s, m, y - X[m], sig, kind, T[s][:3, :3] @ d[0], d[1], d[2]))

    ph_result = None
    if ph is not None:
        normals: dict[str, list[np.ndarray]] = {}
        for (s, m, _x, _sig), d in zip(obs_s, obs_dir):
            if d is not None:
                normals.setdefault(m, []).append(T[s][:3, :3] @ d[0])
        Y = ph["s"] * ph["P"] @ ph["R"].T + ph["t"]
        C_used = ph["C"] / scale[PHOTO]
        residuals = []
        for i, (name, m) in enumerate(zip(ph["names"], ph["markers"])):
            nm = None
            if m in normals:
                v = np.sum(normals[m], axis=0)
                nm = v / np.linalg.norm(v) if np.linalg.norm(v) > 0 else None
            residuals.append(PhotoResidual(name, m, Y[i] - X[m], C_used[3 * i : 3 * i + 3, 3 * i : 3 * i + 3], nm))
        R, sph = ph["R"], ph["s"]
        sim = Similarity(R, ph["t"] + o - sph * R @ ph["centroid"], sph)
        c = ph["col"]
        ph_result = PhotoResult(sim, Ninv[c : c + ph["width"], c : c + ph["width"]].copy(), ph["centroid"].copy(),
                                residuals, ph_unused)
    elif photogrammetry is not None:
        ph_result = PhotoResult(photogrammetry.initial, np.zeros((0, 0)), np.zeros(3), [], ph_unused)

    return Adjustment(
        transforms=transforms,
        markers=marker_xyz,
        origin=o,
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
        cols, blocks = [], []
        if si in scan_col:
            cols.append(scan_col[si])
            blocks.append(np.eye(6))
        if sj in scan_col:
            cols.append(scan_col[sj])
            blocks.append(-np.eye(6))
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
            J[rows, c : c + 3] = -skew(Y[i])
            J[rows, c + 3 : c + 6] = np.eye(3)
            if ph["width"] == 7:
                J[rows, c + 6] = Y[i]
            k = marker_col[m]
            J[rows, k : k + 3] = -np.eye(3)
        W = scale[PHOTO] * ph["W"]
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


def _hops(enabled, fixed, obs, pairs, photo_markers=()) -> dict[str, int]:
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
    q = deque(fixed)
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
