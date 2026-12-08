"""The kinds of observation of the joint adjustment, in one form.

Every kind (a scan's marker observation, an ICP edge, the photogrammetry points) answers the same
questions, and :func:`cloudet.registration.adjust.adjust`, its quick tests and the exact check
(:mod:`cloudet.registration.loo`) ask only these:

* :meth:`linearize` — at the current solution: the residual ``r``, its Jacobian over the unknowns
  (columns), and its weight split by variance class (``Σ W_c = W``); the rows tested together
  (``units``: one per observation; one per point for the photogrammetry);
* :meth:`classes` — its variance classes with how many observations and degrees of freedom each;
* :meth:`sightings` / :meth:`ties` / :meth:`datum_scans` — which scans it links (who is determined);
* :meth:`extra_width`, :meth:`start`, :meth:`update` — unknowns of its own (the photogrammetry's
  similarity);
* :meth:`report` — what the adjustment returns for it; :meth:`prediction_test` — the exact test
  against an adjustment made without it.

Frames: the adjustment solves about an origin ``o``, every frame shifted by −o
(:func:`cloudet.registration.se3.pose_in_shifted_frames`). A scan's correction is a twist applied on
the left in the shifted common frame; ``T`` (exported → common, shifted) and the markers ``X``
(shifted) are the solution. A new kind (a plane seen by several scans: 3 numbers per scan, its offset
along the normal and two tilts, with a surface error) is one more class here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cloudet.registration.markers import DEFAULT_CLASS
from cloudet.registration.se3 import (
    rotate_scaled_covariance,
    rotate_vector,
    transform_point,
    adjoint_of,
    information_rank,
    pose_in_shifted_frames,
    relative_pose_residual,
    rotate_point_blocks,
    shift_information,
    skew,
    so3_exp,
    translate,
)


__all__ = [
    "EDGES",
    "MARKERS",
    "PHOTO",
    "EdgeObservation",
    "Linear",
    "MarkerObservation",
    "PhotogrammetryObservations",
    "Solution",
    "build",
    "class_order",
    "group_test",
    "marker_class_key",
    "prediction_test",
]

MARKERS = "markers"
EDGES = "edges"
PHOTO = "photogrammetry"


def marker_class_key(kind: str) -> str:
    """Variance class of marker kind ``kind``: cones (the default kind) ``"markers"``, the others
    ``"markers:<kind>"`` (e.g. ``"markers:sticker"``)."""
    return MARKERS if kind == DEFAULT_CLASS else f"{MARKERS}:{kind}"


def class_order(keys) -> list[str]:
    """The variance classes in the order reported: cones, the other marker kinds (sorted), the
    photogrammetry when there is one, the edges (always)."""
    keys = set(keys)
    return [MARKERS] + sorted(keys - {MARKERS, PHOTO, EDGES}) + ([PHOTO] if PHOTO in keys else []) + [EDGES]


@dataclass
class Solution:
    """The adjustment's unknowns while it solves (and at its end), all in the frames shifted by −o."""

    o: np.ndarray
    T: dict  # scan → 4×4 exported → common
    X: dict  # marker → 3
    scan_col: dict  # free scan → its first column (6)
    marker_col: dict  # marker → its first column (3)
    scale: dict  # variance class → weight scale
    n: int = 0
    Ninv: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # in these frames
    position_of: dict[str, str] = field(default_factory=dict)
    cone_shift_columns: dict[str, int] = field(default_factory=dict)
    cone_shifts: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class Linear:
    """One observation group linearised: residual ``r`` (k), Jacobian ``J`` (k × len(cols)) over the
    unknowns ``cols``, weight parts ``[(class, k × k)]``, the rows tested together (``units``)."""

    r: np.ndarray
    cols: list
    J: np.ndarray
    weights: list
    units: list

    def __post_init__(self) -> None:
        # the normal equations add J's columns at cols with fancy indexing: a column twice would be
        # overwritten, not added (two parts of one kind on the same unknowns must be summed first)
        if len(set(self.cols)) != len(self.cols):
            raise ValueError("an observation's Jacobian names an unknown twice")

    @property
    def W(self) -> np.ndarray:
        return sum(Wc for _c, Wc in self.weights)


def _dense(blocks: list) -> tuple[list, np.ndarray]:
    """``[(first column, k × w block)]`` → (the columns one by one, the k × Σw Jacobian)."""
    if not blocks:
        return [], np.zeros((0, 0))
    cols = [c + i for c, B in blocks for i in range(B.shape[1])]
    return cols, np.hstack([B for _c, B in blocks])


def group_test(M: np.ndarray, v: np.ndarray, W: np.ndarray):
    """Baarda's test of one observation group: ``v`` = its rows of W r, ``M`` = its block of
    W Q_vv W (Q_vv: the residuals' cofactor), ``W`` its own weight block. The directions with
    a redundancy below 1 % are not tested (nothing else checks them); None when none is left."""
    from scipy.stats import chi2 as chi2_dist

    from cloudet.registration.adjust import OutlierTest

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


def quick_tests(lin: Linear, Ninv: np.ndarray) -> list:
    """Each unit of a linearised group against the rest, every weight kept (:func:`group_test`)."""
    if not lin.cols:
        return [None] * len(lin.units)
    W = lin.W
    WJ = W @ lin.J
    v = W @ lin.r
    Q = Ninv[np.ix_(lin.cols, lin.cols)]
    out = []
    for rows in lin.units:
        M = W[rows, rows] - WJ[rows] @ Q @ WJ[rows].T
        out.append(group_test(0.5 * (M + M.T), v[rows], W[rows, rows]))
    return out


def prediction_test(gap: np.ndarray, J: np.ndarray, cols: list, C_obs: np.ndarray, Ninv: np.ndarray,
                    observed: np.ndarray | None = None):
    """The exact test of an observation left out: ``gap`` (observation − prediction of the adjustment
    made without it) over ``C_obs + J Q Jᵀ`` (Q: that adjustment's covariance of ``cols``). With
    ``observed`` (orthonormal columns), only those directions are tested (an edge says nothing along
    the others)."""
    from scipy.stats import chi2 as chi2_dist

    from cloudet.registration.adjust import OutlierTest

    C = C_obs + (J @ Ninv[np.ix_(cols, cols)] @ J.T if cols else 0.0)
    g = gap
    if observed is not None:
        C = observed.T @ C @ observed
        g = observed.T @ gap
    x2 = float(g @ np.linalg.solve(C, g))
    dof = len(g)
    return OutlierTest(x2, dof, float(chi2_dist.sf(x2, dof)))


class _Scales(dict):
    """Weight scales by variance class; a class not there weighs 1."""

    def __missing__(self, key):
        return 1.0


class _Kind:
    """Defaults: no unknowns of its own, links nothing by itself, gives no marker points."""

    def classes(self) -> list:
        return []

    def parents(self) -> dict:
        return {}

    def sightings(self) -> list:
        return []

    def ties(self, by_marker: dict) -> list:
        return []

    def datum_scans(self, by_marker: dict) -> set:
        return set()

    def extra_width(self) -> int:
        return 0

    def extra_names(self) -> list:
        return []

    def start(self, o, column: int) -> None:
        pass

    def update(self, delta: np.ndarray) -> None:
        pass

    def normals(self, sol: Solution) -> list:
        return []


# ----------------------------------------------------------------------------- a scan's marker


@dataclass
class MarkerObservation(_Kind):
    """Scan ``scan`` measured marker ``marker`` at ``x`` (its exported frame): ``T_s x − X_m = 0``,
    weighted ``1/σ²`` per coordinate, or for a sticker with a normal by ``σ_n² n nᵀ + σ_t² (I − n nᵀ)``
    (``n`` turned with its scan; two variance classes, ``…:normal`` and ``…:tangent``)."""

    scan: str
    marker: str
    x: np.ndarray
    sigma: float  # isotropic σ; for a sticker with a normal the rms per coordinate of σ_n, σ_t
    kind: str
    direction: tuple | None = None  # (unit normal in the scan's frame, σ_n, σ_t)
    xs: np.ndarray | None = None  # x in the shifted frame (start)

    @property
    def parts(self) -> list:
        key = marker_class_key(self.kind)
        return [(key, 3)] if self.direction is None else [(f"{key}:normal", 1), (f"{key}:tangent", 2)]

    def classes(self) -> list:
        return [(c, 1, dim) for c, dim in self.parts]

    def parents(self) -> dict:
        if self.direction is None:
            return {}
        key = marker_class_key(self.kind)
        return {f"{key}:normal": key, f"{key}:tangent": key}

    def sightings(self) -> list:
        return [(self.scan, self.marker, self.x)]

    def start(self, o, column: int) -> None:
        self.xs = self.x - o

    def weights(self, R: np.ndarray, scale: dict) -> list:
        """``[(class, 3 × 3 weight)]`` (``R``: its scan's rotation)."""
        if self.direction is None:
            ((cls, _),) = self.parts
            return [(cls, scale[cls] / self.sigma ** 2 * np.eye(3))]
        nr = R @ self.direction[0]
        P = np.outer(nr, nr)
        (cn, _), (ct, _) = self.parts
        return [(cn, scale[cn] / self.direction[1] ** 2 * P), (ct, scale[ct] / self.direction[2] ** 2 * (np.eye(3) - P))]

    def registered(self, sol: Solution) -> np.ndarray:
        T = sol.T[self.scan]
        return transform_point(T, self._corrected(sol, self.xs))

    def _shift_position(self, sol: Solution) -> str | None:
        position = sol.position_of.get(self.scan, self.scan)
        return position if self.kind == DEFAULT_CLASS and position in sol.cone_shift_columns else None

    def _corrected(self, sol: Solution, x) -> np.ndarray:
        position = self._shift_position(sol)
        return x if position is None else x - sol.cone_shifts[position]

    def _shift_block(self, sol: Solution, blocks: list) -> None:
        if (position := self._shift_position(sol)) is not None:
            blocks.append((sol.cone_shift_columns[position], -sol.T[self.scan][:3, :3]))

    def linearize(self, sol: Solution) -> Linear:
        y = self.registered(sol)
        r = y - sol.X[self.marker]
        blocks = []
        if self.scan in sol.scan_col:
            blocks.append((sol.scan_col[self.scan], np.hstack([-skew(y), np.eye(3)])))
        blocks.append((sol.marker_col[self.marker], -np.eye(3)))
        self._shift_block(sol, blocks)
        cols, J = _dense(blocks)
        return Linear(r, cols, J, self.weights(sol.T[self.scan][:3, :3], sol.scale), [slice(0, 3)])

    def normals(self, sol: Solution) -> list:
        return [] if self.direction is None else [(self.marker, rotate_vector(sol.T[self.scan], self.direction[0]))]

    def report(self, sol: Solution, tests: list, Rg: np.ndarray, ctx: dict) -> None:
        from cloudet.registration.adjust import ObservationResidual

        test = tests[0] if tests else None
        y = self.registered(sol)
        r = Rg.T @ (y - sol.X[self.marker])
        if self.direction is None:
            res = ObservationResidual(self.scan, self.marker, r, self.sigma, self.kind, test=test)
        else:
            d = self.direction
            res = ObservationResidual(self.scan, self.marker, r, self.sigma, self.kind,
                                      Rg.T @ sol.T[self.scan][:3, :3] @ d[0], d[1], d[2], test=test)
        ctx["observations"].append(res)

    def prediction_test(self, b: Solution, scales: dict, photo: PhotogrammetryObservations | None = None,
                        photo_point: tuple | None = None):
        """Against adjustment ``b`` made without this observation (``scales``: its variance classes'
        weight scales; a class it lacks weighs 1): the marker's estimate there, or, when no other scan
        sees it, its photogrammetry point moved by b's similarity (``photo``: b's photogrammetry,
        ``photo_point``: (its xyz, its 3 × 3 covariance in the photogrammetry frame)). None when nothing
        predicts it."""
        if self.scan not in b.T:
            return None
        T = b.T[self.scan]
        y = transform_point(T, self._corrected(b, self.x - b.o))
        blocks = []
        if self.scan in b.scan_col:
            blocks.append((b.scan_col[self.scan], np.hstack([-skew(y), np.eye(3)])))
        C_pred = np.zeros((3, 3))
        if self.marker in b.marker_col:
            pred = b.X[self.marker]
            blocks.append((b.marker_col[self.marker], -np.eye(3)))
        elif photo is not None and photo_point is not None and photo.k:
            p, C_point = photo_point
            Y = photo.s * photo.R @ (np.asarray(p, dtype=np.float64) - photo.centroid)
            pred = Y + photo.t
            C_pred = rotate_scaled_covariance(photo.R, C_point, photo.s) / scales.get(PHOTO, 1.0)
            if photo.width:
                blk = np.hstack([-skew(Y), np.eye(3)] + ([Y[:, None]] if photo.width == 7 else []))
                blocks.append((photo.col, -blk))
        else:
            return None
        self._shift_block(b, blocks)
        W = sum(Wc for _c, Wc in self.weights(b.T[self.scan][:3, :3], _Scales(scales)))
        cols, J = _dense(blocks)
        return prediction_test(y - pred, J, cols, np.linalg.inv(W) + C_pred, b.Ninv)


# ----------------------------------------------------------------------------- an ICP edge


@dataclass
class EdgeObservation(_Kind):
    """ICP between ``source`` and ``target`` gave ``T_ij`` (``T_ij x_source ≈ x_target``, exported frames)
    and a 6 × 6 information on a correction of the source relative to the target about its
    information origin. Residual :func:`~cloudet.registration.se3.relative_pose_residual`."""

    edge: object  # adjust.PairEdge
    Tij: np.ndarray | None = None  # shifted frames (start)
    H: np.ndarray | None = None  # about the origin

    @property
    def source(self) -> str:
        return self.edge.source

    @property
    def target(self) -> str:
        return self.edge.target

    def classes(self) -> list:
        return [(EDGES, 1, information_rank(self.edge.information))]  # the rank does not depend on the origin

    def ties(self, by_marker: dict) -> list:
        return [{self.source, self.target}]

    def start(self, o, column: int) -> None:
        self.Tij = pose_in_shifted_frames(self.edge.transform, o)
        self.H = shift_information(self.edge.information, self.edge.information_origin, o)

    def _blocks(self, sol: Solution) -> list:
        A = adjoint_of(np.linalg.inv(sol.T[self.target]))  # a scan's correction seen in the target's frame
        blocks = []
        if self.source in sol.scan_col:
            blocks.append((sol.scan_col[self.source], A))
        if self.target in sol.scan_col:
            blocks.append((sol.scan_col[self.target], -A))
        return blocks

    def linearize(self, sol: Solution) -> Linear:
        e = relative_pose_residual(sol.T[self.source], self.Tij, sol.T[self.target])
        cols, J = _dense(self._blocks(sol))
        return Linear(e, cols, J, [(EDGES, sol.scale[EDGES] * self.H)], [slice(0, 6)])

    def report(self, sol: Solution, tests: list, Rg: np.ndarray, ctx: dict) -> None:
        from cloudet.registration.adjust import EdgeResidual
        test = tests[0] if tests else None
        e = relative_pose_residual(sol.T[self.source], self.Tij, sol.T[self.target])
        ctx["edges"].append(EdgeResidual(self.source, self.target, e, float(e @ (sol.scale[EDGES] * self.H) @ e),
                                         information_rank(self.H), test))

    def prediction_test(self, b: Solution, weight_scale: float):
        """Against adjustment ``b`` made without the edge, in the frame its information is given in: the
        target's exported frame about the edge's information origin p (there the information applies as
        given, and its rank is read reliably), only in the directions it observes; its covariance
        ``information⁻¹ / weight_scale``. None when a scan is not in ``b`` or the edge observes nothing."""
        from cloudet.registration.se3 import pose_from_shifted_frames

        if self.source not in b.T or self.target not in b.T:
            return None
        p = np.asarray(self.edge.information_origin, dtype=np.float64)
        Ti = pose_in_shifted_frames(pose_from_shifted_frames(b.T[self.source], b.o), p)
        Tj = pose_in_shifted_frames(pose_from_shifted_frames(b.T[self.target], b.o), p)
        gap = relative_pose_residual(Ti, pose_in_shifted_frames(self.edge.transform, p), Tj)
        H = weight_scale * self.edge.information
        w, U = np.linalg.eigh(0.5 * (H + H.T))
        seen = w > w.max() * 1e-12 if w.size and w.max() > 0 else np.zeros(6, dtype=bool)
        if not seen.any():
            return None
        # a correction twist (about b's origin, b's frame) seen in the target's frame about p
        A = adjoint_of(translate(-p) @ np.linalg.inv(pose_from_shifted_frames(b.T[self.target], b.o)) @ translate(b.o))
        blocks = []
        if self.source in b.scan_col:
            blocks.append((b.scan_col[self.source], A))
        if self.target in b.scan_col:
            blocks.append((b.scan_col[self.target], -A))
        cols, J = _dense(blocks)
        Us = U[:, seen]
        C_obs = Us @ np.diag(1.0 / w[seen]) @ Us.T
        return prediction_test(gap, J, cols, C_obs, b.Ninv, observed=Us)


# ----------------------------------------------------------------------------- the photogrammetry


@dataclass
class PhotogrammetryObservations(_Kind):
    """Point ``p`` (photogrammetry frame) is sticker ``m``: ``s R p + t − X_m = 0``, all points weighted
    together by the inverse of one covariance (correlations allowed; class ``photogrammetry``). The
    similarity (R, t, s) photogrammetry → common frame is unknown (7 columns, 6 with the scale held, 0
    in the photogrammetry frame where it is held at ``initial``); t is that of the points' centroid,
    shifted by −o. Only the points of stickers a scan observes are used (``unused``: the others)."""

    names: list
    markers: list
    centroid: np.ndarray
    P: np.ndarray  # points about their centroid
    C: np.ndarray  # their covariance (photogrammetry frame)
    initial: object  # photogrammetry.Similarity
    fixed_scale: bool
    datum: bool  # the photogrammetry frame: held at initial
    unused: list = field(default_factory=list)
    W0: np.ndarray | None = None
    R: np.ndarray | None = None
    t: np.ndarray | None = None
    s: float = 1.0
    col: int = 0

    @classmethod
    def from_points(cls, photo, observed: set, datum: bool) -> "PhotogrammetryObservations":
        keep = [i for i, m in enumerate(photo.markers) if m in observed]
        unused = [photo.names[i] for i in range(len(photo.names)) if i not in set(keep)]
        if keep:
            rows = np.array([3 * i + k for i in keep for k in range(3)])
            P = photo.xyz[keep]
            C = photo.covariance[np.ix_(rows, rows)]
            centroid = P.mean(axis=0)
            return cls([photo.names[i] for i in keep], [photo.markers[i] for i in keep], centroid, P - centroid, C,
                       photo.initial, photo.fixed_scale, datum, unused, np.linalg.inv(C))
        return cls([], [], np.zeros(3), np.zeros((0, 3)), np.zeros((0, 0)), photo.initial, photo.fixed_scale,
                   datum, unused)

    @property
    def k(self) -> int:
        return len(self.markers)

    @property
    def width(self) -> int:
        return 0 if (self.datum or not self.k) else 6 if self.fixed_scale else 7

    def classes(self) -> list:
        return [(PHOTO, self.k, 3 * self.k)] if self.k else []

    def ties(self, by_marker: dict) -> list:
        # the photogrammetry ties every scan that sees one of its stickers
        return [set().union(*(by_marker.get(m, set()) for m in self.markers))] if self.k else []

    def datum_scans(self, by_marker: dict) -> set:
        # the photogrammetry frame: the scans that see one of its stickers are one link from it
        return set().union(*(by_marker.get(m, set()) for m in self.markers)) if self.datum and self.k else set()

    def extra_width(self) -> int:
        return self.width

    def extra_names(self) -> list:
        return [f"photogrammetry[{k}]" for k in ("rx", "ry", "rz", "tx", "ty", "tz", "scale")[: self.width]]

    def start(self, o, column: int) -> None:
        if not self.k:
            return
        self.col = column
        S0 = self.initial
        self.R = np.asarray(S0.rotation, dtype=np.float64)
        self.s = 1.0 if self.fixed_scale else float(S0.scale)
        self.t = self.s * self.R @ self.centroid + np.asarray(S0.translation, dtype=np.float64) - o

    def update(self, delta: np.ndarray) -> None:
        if not self.width:
            return
        c = self.col
        self.R = so3_exp(delta[c : c + 3]) @ self.R
        self.t = self.t + delta[c + 3 : c + 6]
        if self.width == 7:
            self.s = self.s * float(np.exp(delta[c + 6]))

    def covariance_common(self) -> np.ndarray:
        """The points' covariance in the common frame, where their residuals are (s R p: the
        photogrammetry frame's covariance turned and scaled)."""
        return self.s ** 2 * rotate_point_blocks(self.C, self.R)

    def weight_common(self) -> np.ndarray:
        """The inverse of :meth:`covariance_common`: an anisotropic σ weighs the residual along the
        photogrammetry's own axes."""
        return rotate_point_blocks(self.W0, self.R) / self.s ** 2

    def _jacobian(self, sol: Solution, Y: np.ndarray) -> tuple[list, np.ndarray]:
        blocks = []
        k3 = 3 * self.k
        if self.width:
            Js = np.zeros((k3, self.width))
            for i in range(self.k):
                Js[3 * i : 3 * i + 3, :3] = -skew(Y[i])
                Js[3 * i : 3 * i + 3, 3:6] = np.eye(3)
                if self.width == 7:
                    Js[3 * i : 3 * i + 3, 6] = Y[i]
            blocks.append((self.col, Js))
        for i, m in enumerate(self.markers):
            Jm = np.zeros((k3, 3))
            Jm[3 * i : 3 * i + 3] = -np.eye(3)
            blocks.append((sol.marker_col[m], Jm))
        return _dense(blocks)

    def linearize(self, sol: Solution) -> Linear:
        Y = self.s * self.P @ self.R.T
        r = (Y + self.t - np.array([sol.X[m] for m in self.markers])).ravel()
        cols, J = self._jacobian(sol, Y)
        units = [slice(3 * i, 3 * i + 3) for i in range(self.k)]
        return Linear(r, cols, J, [(PHOTO, sol.scale[PHOTO] * self.weight_common())], units)

    def datum_motion(self, o) -> np.ndarray | None:
        """In the photogrammetry frame: G, photogrammetry → solving frame (unshifted); every result is
        moved by G⁻¹. None otherwise."""
        if not (self.datum and self.k):
            return None
        G = np.eye(4)
        G[:3, :3], G[:3, 3] = self.R, self.t + o - self.R @ self.centroid
        return G

    def report(self, sol: Solution, tests: list, Rg: np.ndarray, ctx: dict) -> None:
        from cloudet.registration.adjust import PhotoResidual, PhotoResult
        from cloudet.registration.photogrammetry import Similarity

        if not self.k:
            ctx["photogrammetry"] = PhotoResult(self.initial, np.zeros((0, 0)), np.zeros(3), [], self.unused)
            return
        normals: dict = {}
        for m, nm in ctx["normals"]:
            normals.setdefault(m, []).append(nm)
        Y = self.s * self.P @ self.R.T + self.t
        C_used = self.covariance_common() / sol.scale[PHOTO]  # in the common frame, as the residuals
        residuals = []
        for i, (name, m) in enumerate(zip(self.names, self.markers)):
            nm = None
            if m in normals:
                v = np.sum(normals[m], axis=0)
                nm = Rg.T @ v / np.linalg.norm(v) if np.linalg.norm(v) > 0 else None
            residuals.append(PhotoResidual(name, m, Rg.T @ (Y[i] - sol.X[m]),
                                           Rg.T @ C_used[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] @ Rg, nm, tests[i]))
        if self.datum:  # held at the identity: known exactly
            sim, cov_sim = Similarity(np.eye(3), np.zeros(3), 1.0), np.zeros((6, 6))
        else:
            c = self.col
            sim = Similarity(self.R, self.t + sol.o - self.s * self.R @ self.centroid, self.s)
            cov_sim = sol.Ninv[c : c + self.width, c : c + self.width].copy()
        ctx["photogrammetry"] = PhotoResult(sim, cov_sim, self.centroid.copy(), residuals, self.unused)

    def point_prediction_test(self, b: Solution, marker: str, p, C_point, weight_scale: float):
        """A point left out, against adjustment ``b`` (this object: b's photogrammetry): its sticker's
        estimate there, with b's similarity. ``C_point``: its 3 × 3 covariance (photogrammetry frame)."""
        if marker not in b.marker_col or not self.k:
            return None
        Y = self.s * self.R @ (np.asarray(p, dtype=np.float64) - self.centroid)
        blocks = [(b.marker_col[marker], -np.eye(3))]
        if self.width:
            blocks.append((self.col, np.hstack([-skew(Y), np.eye(3)] + ([Y[:, None]] if self.width == 7 else []))))
        cols, J = _dense(blocks)
        C = rotate_scaled_covariance(self.R, C_point, self.s) / weight_scale
        return prediction_test(Y + self.t - b.X[marker], J, cols, C, b.Ninv)


# ----------------------------------------------------------------------------- building them


def marker_observations(markers, known: set, in_use: set, default_sigma_mm: float | None) -> list:
    """The used marker observations of the enabled scans (an unknown scan is an error)."""
    out = []
    if markers is None:
        return out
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
            raise ValueError(f"{o.scan}/{o.marker}: no sigma_mm (set it in markers.json or pass default_sigma_mm)")
        out.append(MarkerObservation(o.scan, o.marker, np.asarray(o.xyz, dtype=np.float64), float(sigma), o.kind,
                                     (np.asarray(o.normal, dtype=np.float64), float(o.sigma_n_mm), float(o.sigma_t_mm))
                                     if aniso else None))
    return out


def edge_observations(edges, known: set, in_use: set) -> list:
    """The edges between enabled scans (an unknown scan is an error)."""
    out = []
    for e in edges:
        for sid in (e.source, e.target):
            if sid not in known:
                raise ValueError(f"edge {e.source}->{e.target}: unknown scan {sid!r}")
        if e.source in in_use and e.target in in_use:
            out.append(EdgeObservation(e))
    return out


def build(known: set, in_use: set, *, markers=None, edges=(), photogrammetry=None,
          default_sigma_mm: float | None = None, photogrammetry_datum: bool = False) -> list:
    """Every observation of an adjustment, in the order they are reported: the marker observations,
    the photogrammetry (its points of stickers a scan observes), the edges. ``known``: every scan of
    the project; ``in_use``: the enabled ones (observations touching another are left out)."""
    if photogrammetry_datum:
        if photogrammetry is None:
            raise ValueError("the photogrammetry frame needs photogrammetry points matched to stickers")
        if not photogrammetry.fixed_scale:
            raise ValueError("the photogrammetry frame needs the photogrammetry scale held at 1")
    out: list = marker_observations(markers, known, in_use, default_sigma_mm)
    if photogrammetry is not None:
        observed = {m for o in out for _s, m, _x in o.sightings()}
        group = PhotogrammetryObservations.from_points(photogrammetry, observed, photogrammetry_datum)
        if photogrammetry_datum and not group.k:
            raise ValueError("the photogrammetry frame needs photogrammetry points on stickers the scans observe")
        out.append(group)
    return out + edge_observations(edges, known, in_use)
