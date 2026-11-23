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
from cloudet.registration.scans import ScanSet
from cloudet.registration.se3 import (
    shift_information,
    skew,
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
    "ScanDiagnostics",
    "adjust",
    "marker_class_key",
    "point_to_plane_information",
]

MARKERS = "markers"
EDGES = "edges"

# Relative eigenvalue (after Jacobi scaling) below which the normal matrix is
# treated as singular: some scan / marker is not determined by the data.
_SINGULAR_REL = 1e-12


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
    max_iterations: int = 50,
    tol: float = 1e-9,
) -> Adjustment:
    """Solve scan corrections and marker positions; see the module docstring.

    ``fixed_variance``: class keys (e.g. ``"markers:sticker"``) whose weights
    variance component estimation leaves as given; useful when a class has
    too few observations for its factor to be estimated. A key holds its
    sub-classes too (``"markers:sticker"`` holds ``…:normal`` and
    ``…:tangent``; either can be held alone; ``"markers"`` holds the cones only).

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
    class_keys = [MARKERS] + sorted(set(obs_cls) - {MARKERS}) + [EDGES]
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

    hops = _hops(enabled, fixed, obs, pairs)
    unlinked = [s for s in enabled if s not in hops]
    if unlinked:
        raise ValueError(f"scans not linked to a fixed scan: {', '.join(unlinked)}")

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
                n, T, X, obs_s, obs_parts, obs_dir, edges_s, scan_col, marker_col, scale
            )
            _check_singular(N, free, marker_names)
            delta = np.linalg.solve(N, -b)
            for s, c in scan_col.items():
                T[s] = twist_retract(delta[c : c + 6]) @ T[s]
            for m, c in marker_col.items():
                X[m] = X[m] + delta[c : c + 3]
            if float(np.max(np.abs(delta))) < tol:
                converged = True
                break

        N, b, Nc, chi = _normal_equations(
            n, T, X, obs_s, obs_parts, obs_dir, edges_s, scan_col, marker_col, scale
        )
        Ninv = np.linalg.inv(N) if n else np.zeros((0, 0))
        counts = {c: obs_cls.count(c) for c in class_keys}
        counts[EDGES] = len(edges_s)
        dofs = {c: 0 for c in class_keys}
        for parts in obs_parts:
            for c, dim in parts:
                dofs[c] += dim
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

    return Adjustment(
        transforms=transforms,
        markers=marker_xyz,
        origin=o,
        iterations=iterations,
        converged=converged,
        sigma0_sq=sigma0_sq,
        classes=stats,
        scans=scan_diag,
        edges=edge_res,
        observations=obs_res,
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


def _normal_equations(n, T, X, obs_s, obs_parts, obs_dir, edges_s, scan_col, marker_col, scale):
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


def _check_singular(N, free, marker_names):
    if N.size == 0:
        return
    d = np.diag(N)
    names = [f"{s}[{k}]" for s in free for k in ("rx", "ry", "rz", "tx", "ty", "tz")]
    names += [f"marker {m}[{k}]" for m in marker_names for k in "xyz"]
    bad = [names[i] for i in np.flatnonzero(d <= 0)]
    if bad:
        raise ValueError(f"unknowns with no observation: {', '.join(bad)}")
    D = 1.0 / np.sqrt(d)
    Ns = N * D[:, None] * D[None, :]
    w, v = np.linalg.eigh(Ns)
    if w[0] < _SINGULAR_REL * w[-1]:
        null = np.abs(v[:, 0])
        idx = np.flatnonzero(null > 0.3 * null.max())
        raise ValueError(
            "the data leave some unknowns undetermined (e.g. a scan linked only by "
            "collinear markers or by parallel planes): " + ", ".join(names[i] for i in idx)
        )


def _hops(enabled, fixed, obs, pairs) -> dict[str, int]:
    adj: dict[str, set[str]] = {s: set() for s in enabled}
    for e in pairs:
        adj[e.source].add(e.target)
        adj[e.target].add(e.source)
    by_marker: dict[str, set[str]] = {}
    for s, m, _, _ in obs:
        by_marker.setdefault(m, set()).add(s)
    for group in by_marker.values():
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
