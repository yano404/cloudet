"""Fit shared faces and carry scan and point uncertainty."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from cloudet.measure.constants import MAX_MERGE_ANGLE_DEG
from cloudet.core.plane_uncertainty import face_axes
from cloudet.core.se3 import transform_rows
from cloudet.core.plane import Plane
from cloudet.measure.saved_faces import FacePlane
from cloudet.core.pose_uncertainty import (
    PlaneObservation,
    PoseCovariance,
    observation_offset_covariance,
    register_plane,
)


def _chi2_quantile(dof: int, z: float = 3.090) -> float:
    """Wilson–Hilferty approximation of the χ² quantile (z: the normal quantile; 3.09 ↔ 0.999)."""
    k = float(dof)
    return k * (1.0 - 2.0 / (9.0 * k) + z * np.sqrt(2.0 / (9.0 * k))) ** 3


def _consistency(alias: str, mine: list, h: np.ndarray, C: np.ndarray, at: np.ndarray) -> dict:
    """Whether the observations merged as one face agree: their normals within MAX_MERGE_ANGLE_DEG
    and their heights at one common point ``at`` (``h``: each observation's plane there, along the merged
    normal; ``C``: their covariance with every observation's offset and tilt error and the poses), χ² with
    m − 1 degrees of freedom below its 0.999 quantile. One point for all, not each at its own centre: planes
    a little apart in angle are compared where they are compared, the tilts' lever arms in C. A wrong
    merge (another face, a plate's other side) would otherwise only shrink the 1σ. Refused with the
    numbers; kept in the result when accepted."""
    if len(mine) < 2:
        return {}
    ref = mine[0].n_world
    angles = [float(np.degrees(np.arccos(min(1.0, abs(float(o.n_world @ ref)))))) for o in mine[1:]]
    W = np.linalg.pinv(C)
    one = np.ones(len(mine))
    precision = float(one @ W @ one)
    if precision <= 0 or not np.isfinite(precision):
        raise ValueError(f"faces.{alias}: the offset has no usable variance")
    w = W @ one / precision
    r = h - float(w @ h)
    chi2 = float(r @ W @ r)
    dof = len(mine) - 1
    limit = _chi2_quantile(dof)
    out = {"chi2": chi2, "dof": dof, "chi2_limit": limit, "max_angle_deg": max(angles),
           "residuals_mm": r.tolist(), "at": np.asarray(at, dtype=np.float64).tolist()}
    labels = ", ".join(o.face.label for o in mine)
    if max(angles) > MAX_MERGE_ANGLE_DEG:
        raise ValueError(f"faces.{alias}: the normals of {labels} differ by {max(angles):.2f}° "
                         f"(> {MAX_MERGE_ANGLE_DEG}°): not one face")
    if chi2 > limit:
        raise ValueError(f"faces.{alias}: the offsets of {labels} disagree (χ² {chi2:.1f} > {limit:.1f} for "
                         f"{dof} dof; residuals {', '.join(f'{x * 1e3:.0f} µm' for x in r)}): not one face, "
                         "or the registration does not hold them together")
    return out


def _rotation(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-15:
        return np.eye(3)
    k = w / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


@dataclass
class _Obs:
    alias: str
    face: FacePlane
    scan: str
    n_world: np.ndarray  # nominal, registered frame
    c_world: np.ndarray
    fit_var: float  # offset along the normal
    a1_world: np.ndarray = None  # the face's in-plane axes (registered frame)
    a2_world: np.ndarray = None
    tilt_cov: np.ndarray = None  # 2 × 2 about a1, a2 (rad²)


@dataclass(frozen=True)
class PhotoFace:
    """A face's photogrammetry: its stickers' points (registered frame), their covariance (3k × 3k, as the
    registration weighted them), the sticker thickness and its 1σ (the face lies that far below the points,
    against the face's normal). ``names``: the points' names (their columns in the pose cross covariance)."""

    names: tuple
    points: np.ndarray
    covariance: np.ndarray
    thickness_mm: float = 0.285
    thickness_sigma_mm: float = 0.02
    outward: np.ndarray | None = None  # the side the stickers stand out to (registered), None: unknown
    outward_source: str = "stickers"  # "stickers" (the registration's sticker observations) or "shape"


LLP_MODES = ("full", "position")


@dataclass
class MultiScanModel:
    """The faces of a recipe as functions of the random variables ``z = [twist of every registered
    scan (6 each) | per observation: offset error along its normal, tilt about its a1, a2]``."""

    pose: PoseCovariance
    faces: dict[str, list[FacePlane]]
    face_sigma_mm: float
    fixed: frozenset = frozenset()  # scans fixed by the registration (no pose covariance by definition)
    tilts: dict = field(default_factory=dict)  # face label -> 2 × 2 tilt covariance (none: no tilt error)
    include_cross: bool = True
    sign_faces: frozenset | None = None  # faces whose results depend on their normal's sign (None: all)
    deltas: dict = field(default_factory=dict)  # face → its surface error (mm; none: face_sigma_mm)
    llp: dict = field(default_factory=dict)  # face → "full" | "position": how its LLP planes are used
    photo: dict = field(default_factory=dict)  # face → PhotoFace: its photogrammetry plane as an observation
    photo_cross: dict = field(default_factory=dict)  # (scan, point name) → 6 × 3 Cov(twist, point), registered
    include_photo_cross: bool = True
    obs: list[_Obs] = field(init=False)
    scans: list[str] = field(init=False)
    weights: dict[str, np.ndarray] = field(init=False)  # fixed GLS weights per face
    normals: dict[str, np.ndarray] = field(init=False)  # nominal merged normals
    ref_points: dict[str, np.ndarray] = field(init=False)  # GLS-weighted centroids on the merged planes
    consistency: dict[str, dict] = field(init=False)  # merged faces: χ² of their offsets, normal angles
    gls: dict = field(init=False)  # faces merged as planes by GLS (photogrammetry or position only): their setup
    n_photo: int = field(init=False, default=0)  # the photogrammetry variables (points and thicknesses)

    def __post_init__(self) -> None:
        self.obs = []
        for alias, planes in self.faces.items():
            for p in planes:
                if p.scan not in self.pose.transforms:
                    raise KeyError(f"faces.{alias}: {p.scan} has no registration (transforms.json)")
                if p.scan not in self.pose.scan_columns and p.scan not in self.fixed:
                    raise KeyError(f"faces.{alias}: {p.scan} is neither fixed nor in covariance.npz: its pose "
                                   "uncertainty is unknown (adjust again)")
                r = register_plane(self._observation(p, alias), self.pose)
                # Plane's sign rule (largest normal component positive) decides the direction of offsets,
                # rotations and flips in the recipe: refused where it differs between the scan's frame and
                # the registered one (the recipe would build on the other side).
                # Only where a result depends on it (offset, rotate, the frame: sign_dependent_faces).
                matters = self.sign_faces is None or alias in self.sign_faces
                if matters and (Plane(p.normal, 0.0).normal @ p.normal) * (Plane(r.normal, 0.0).normal @ r.normal) < 0:
                    raise ValueError(f"faces.{alias}: {p.label}'s normal changes sign convention in the registered "
                                     "frame; offsets and rotations of the recipe would reverse (not supported yet)")
                R = self.pose.transforms[p.scan][:3, :3]
                a1, a2, _L1, _L2 = face_axes(p)
                tilt = np.asarray(self.tilts.get(id(p), self.tilts.get(p.label, np.zeros((2, 2)))), dtype=np.float64)
                self.obs.append(_Obs(alias, p, p.scan, r.normal, r.center, r.fit_var_mm2, R @ a1, R @ a2, tilt))
        self.scans = sorted({o.scan for o in self.obs if o.scan in self.pose.scan_columns}
                            | {s for (s, _n) in self.photo_cross if s in self.pose.scan_columns and self.photo})
        for alias, mode in self.llp.items():
            if mode not in LLP_MODES:
                raise ValueError(f"faces.{alias}: llp must be one of {LLP_MODES}, not {mode!r}")
        self._photo_col, k = {}, 0  # face → its first photogrammetry variable (after the observations')
        for alias, ph in self.photo.items():
            if len(ph.points) < 3:
                raise ValueError(f"faces.{alias}: a photogrammetry plane needs 3 points ({len(ph.points)})")
            self._photo_col[alias] = k
            k += 3 * len(ph.points) + 1  # the points, then the sticker thickness
        self.n_photo = k
        self.weights, self.normals, self.ref_points, self.consistency, self.gls = {}, {}, {}, {}, {}
        for alias in self.faces:
            mine = [o for o in self.obs if o.alias == alias]
            if alias in self.photo:  # position only needs the photogrammetry plane for the direction
                self._setup_gls(alias, mine)
                continue
            if not mine:
                raise ValueError(f"faces.{alias}: no plane observes it")
            n = np.zeros(3)
            for o in mine:
                n += o.n_world if o.n_world @ mine[0].n_world >= 0 else -o.n_world
            n /= np.linalg.norm(n)
            regs = [register_plane(self._observation(o.face, alias), self.pose) for o in mine]
            C = observation_offset_covariance(regs, self.pose, n, include_cross=self.include_cross)
            W = np.linalg.pinv(C)
            one = np.ones(len(mine))
            precision = float(one @ W @ one)
            if precision <= 0 or not np.isfinite(precision):
                raise ValueError(f"faces.{alias}: the offset has no usable variance")
            w = W @ one / precision
            self.weights[alias] = w
            self.normals[alias] = n
            if len(mine) > 1:
                at = self._common_point(mine)
                h, Ch = self._heights_at(alias, n, at)
                self.consistency[alias] = _consistency(alias, mine, h, Ch, at)
            else:
                self.consistency[alias] = {}
            c = sum(wi * o.c_world for wi, o in zip(w, mine))
            off = float(sum(wi * float(n @ o.c_world) for wi, o in zip(w, mine)))
            self.ref_points[alias] = c + (off - float(n @ c)) * n

    def _obs_plane(self, k: int, z: np.ndarray, col: dict, o0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Observation ``k``'s plane (normal, a point) in the registered frame for the variables ``z``."""
        o = self.obs[k]
        e, t1, t2 = z[self.n_pose + 3 * k:self.n_pose + 3 * k + 3]
        n = o.n_world + t1 * o.a1_world + t2 * o.a2_world  # the fit's tilt, about the face's centre
        n = n / np.linalg.norm(n)
        c = o.c_world + e * o.n_world
        if o.scan in col:
            xi = z[col[o.scan]:col[o.scan] + 6]
            R = _rotation(xi[:3])
            n = R @ n
            c = R @ (c - o0) + o0 + xi[3:]
        return n, c

    def _common_point(self, mine: list) -> np.ndarray:
        """Where a merged face's observations are compared: the centre of their extents together (the mean of
        their corners, registered frame)."""
        pts = []
        for o in mine:
            T = self.pose.transforms[o.scan]
            pts.append(transform_rows(T, np.asarray(o.face.corners, dtype=np.float64)))
        return np.vstack(pts).mean(axis=0)

    def _heights_at(self, alias: str, n: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each observation's plane of ``alias`` at ``at`` along ``n`` (mm, nominal) and their covariance from
        the poses (blocks between scans as ``include_cross``) and each observation's offset and tilt errors."""
        ks = [k for k, o in enumerate(self.obs) if o.alias == alias]
        col = {s: 6 * i for i, s in enumerate(self.scans)}
        o0 = self.pose.origin

        def heights(z):
            out = []
            for k in ks:
                nk, ck = self._obs_plane(k, z, col, o0)
                out.append(float(nk @ (ck - at)) / float(nk @ n))  # along n from at to the plane
            return np.array(out)

        z0 = np.zeros(self.size)
        h0 = heights(z0)
        steps = self._steps()
        cols = sorted({c for k in ks if self.obs[k].scan in col for c in range(col[self.obs[k].scan], col[self.obs[k].scan] + 6)}
                      | {self.n_pose + 3 * k + j for k in ks for j in range(3)})
        J = np.zeros((len(ks), self.size))
        for c in cols:
            dz = np.zeros(self.size)
            dz[c] = steps[c]
            J[:, c] = (heights(dz) - heights(-dz)) / (2.0 * steps[c])
        Cz = self.joint_covariance()
        Ch = J @ Cz @ J.T
        return h0, 0.5 * (Ch + Ch.T)

    def _observation(self, p: FacePlane, alias: str | None = None) -> PlaneObservation:
        return PlaneObservation(p.scan, p.normal, p.center, n_points=p.n_points,
                                face_sigma_mm=float(self.deltas.get(alias, self.face_sigma_mm)), sigma_point_mm=p.sigma_point_mm)

    @property
    def n_pose(self) -> int:
        return 6 * len(self.scans)

    @property
    def size(self) -> int:
        return self.n_pose + 3 * len(self.obs) + self.n_photo

    @property
    def n_fit(self) -> int:
        return 3 * len(self.obs)

    def photo_block(self) -> np.ndarray:
        """The photogrammetry variables' covariance: each face's points (as weighted), its thickness."""
        B = np.zeros((self.n_photo, self.n_photo))
        for alias, ph in self.photo.items():
            c, k3 = self._photo_col[alias], 3 * len(ph.points)
            B[c:c + k3, c:c + k3] = ph.covariance
            B[c + k3, c + k3] = ph.thickness_sigma_mm ** 2
        return B

    def cross_block(self, pose: PoseCovariance | None = None) -> np.ndarray:
        """Cov(scan twists, photogrammetry points) (n_pose × n_photo): the points are observations of the
        registration too; zeros when not included or not known."""
        X = np.zeros((self.n_pose, self.n_photo))
        if not self.include_photo_cross or pose is not None:
            return X
        col = {s: 6 * i for i, s in enumerate(self.scans)}
        for alias, ph in self.photo.items():
            c = self._photo_col[alias]
            for j, name in enumerate(ph.names):
                for s, i in col.items():
                    blk = self.photo_cross.get((s, name))
                    if blk is not None:
                        X[i:i + 6, c + 3 * j:c + 3 * j + 3] = blk
        return X

    def joint_covariance(self) -> np.ndarray:
        """Cov(z): poses, the LLP planes' fit errors, the photogrammetry points and thicknesses, and the
        poses' covariance with the points."""
        n0, n1 = self.n_pose, self.n_pose + self.n_fit
        C = np.zeros((self.size, self.size))
        C[:n0, :n0] = self.pose_block()
        C[n0:n1, n0:n1] = self.fit_block()
        C[n1:, n1:] = self.photo_block()
        X = self.cross_block()
        C[:n0, n1:] = X
        C[n1:, :n0] = X.T
        return C

    # ------------------------------------------------------------------ a face merged as a plane (GLS)

    def _photo_heights(self, alias: str, z: np.ndarray, g: dict) -> np.ndarray:
        ph = self.photo[alias]
        c = self.n_pose + self.n_fit + self._photo_col[alias]
        k = len(ph.points)
        P = ph.points + z[c:c + 3 * k].reshape(k, 3)
        return (P - g["a"]) @ g["n0"]

    def _gls_y(self, alias: str, z: np.ndarray) -> np.ndarray:
        """The face's observations for the variables ``z``: each LLP plane as (height at a, slopes along
        e_u, e_v) along n0, or (position only) its height at its own centre; then the photogrammetry plane
        (weighted fit of the stickers' heights) less the sticker thickness."""
        g = self.gls[alias]
        col = {s: 6 * i for i, s in enumerate(self.scans)}
        o0 = self.pose.origin
        a, n0, eu, ev = g["a"], g["n0"], g["eu"], g["ev"]
        out = []
        for k, (uk, vk) in zip(g["ks"], g["uv"]):
            nk, ck = self._obs_plane(k, z, col, o0)
            den = float(nk @ n0)
            if g["mode"] == "position":
                out.append(float(nk @ (ck - a - uk * eu - vk * ev)) / den)
            else:
                out += [float(nk @ (ck - a)) / den, -float(nk @ eu) / den, -float(nk @ ev) / den]
        if alias in self.photo:
            h = self._photo_heights(alias, z, g)
            th = self.photo[alias].thickness_mm + z[self.n_pose + self.n_fit + self._photo_col[alias]
                                                    + 3 * len(self.photo[alias].points)]
            theta = g["photo_gain"] @ h
            out += [float(theta[0]) - th, float(theta[1]), float(theta[2])]
        return np.asarray(out)

    def _setup_gls(self, alias: str, mine: list) -> None:
        """A face merged by GLS of plane parameters θ = (height at a, slope u, slope v) along n0:
        observations its LLP planes (full: θ each; position only: the height at each plane's centre) and its
        photogrammetry plane, with their full covariance (poses, fits, points, thickness, and the poses'
        covariance with the points). The gain is fixed at the nominal values (linear propagation)."""
        ph = self.photo.get(alias)
        mode = self.llp.get(alias, "full")
        pts = [np.asarray(ph.points)] if ph is not None else []
        for o in mine:
            T = self.pose.transforms[o.scan]
            pts.append(transform_rows(T, np.asarray(o.face.corners, dtype=np.float64)))
        a = np.vstack(pts).mean(axis=0)
        if ph is not None:  # the stickers' plane's normal (their scatter's least direction)
            Q = ph.points - ph.points.mean(axis=0)
            n0 = np.linalg.eigh(Q.T @ Q)[1][:, 0]
        else:
            n0 = np.sum([o.n_world if o.n_world @ mine[0].n_world >= 0 else -o.n_world for o in mine], axis=0)
        n0 = n0 / np.linalg.norm(n0)
        if ph is not None and ph.outward is not None:  # the stickers stand out: the thickness is taken off there
            if float(ph.outward @ n0) < 0:
                n0 = -n0
        elif mine and np.sum([np.sign(o.n_world @ n0) for o in mine]) < 0:
            n0 = -n0  # (the planes' sign rule: the side is not known)
        elif not mine and ph is not None and np.linalg.norm(self._outward(alias)) > 0 and self._outward(alias) @ n0 < 0:
            n0 = -n0
        eu = np.cross(n0, [0.0, 0.0, 1.0]) if abs(n0[2]) < 0.9 else np.cross(n0, [1.0, 0.0, 0.0])
        eu /= np.linalg.norm(eu)
        ev = np.cross(n0, eu)
        ks = [self.obs.index(o) for o in mine]
        uv = [(float((o.c_world - a) @ eu), float((o.c_world - a) @ ev)) for o in mine]
        g = {"a": a, "n0": n0, "eu": eu, "ev": ev, "ks": ks, "uv": uv, "mode": mode}
        H = []
        for uk, vk in uv:
            H += [[1.0, uk, vk]] if mode == "position" else [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        if ph is not None:
            Pc = ph.points - a
            A = np.c_[np.ones(len(Pc)), Pc @ eu, Pc @ ev]
            s2 = np.array([float(n0 @ ph.covariance[3 * j:3 * j + 3, 3 * j:3 * j + 3] @ n0) for j in range(len(Pc))])
            if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
                raise ValueError(f"faces.{alias}: a photogrammetry point has no usable variance")
            L = A.T / s2
            g["photo_gain"] = np.linalg.solve(L @ A, L)
            H += [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        H = np.asarray(H, dtype=np.float64)
        self.gls[alias] = g
        y0 = self._gls_y(alias, np.zeros(self.size))
        # Cov(y) by central differences over the variables (y is nearly linear in z)
        steps = self._steps()
        J = np.zeros((len(y0), self.size))
        for c in range(self.size):
            dz = np.zeros(self.size)
            dz[c] = steps[c]
            J[:, c] = (self._gls_y(alias, dz) - self._gls_y(alias, -dz)) / (2.0 * steps[c])
        Cz = self.joint_covariance()
        Cy = J @ Cz @ J.T
        Cy = 0.5 * (Cy + Cy.T)
        W = np.linalg.pinv(Cy)
        N = H.T @ W @ H
        K = np.linalg.solve(N, H.T @ W)
        theta = K @ y0
        r = y0 - H @ theta
        R = np.eye(len(y0)) - H @ K
        g.update({"H": H, "K": K, "theta": theta, "Cy": Cy, "J": J})
        rows = []  # which observation each row is (for the χ² by kind)
        for o in mine:
            rows += [f"llp:{o.scan}"] * (1 if mode == "position" else 3)
        rows += ["photogrammetry"] * (3 if ph is not None else 0)
        chi_rows = r * (W @ r)
        dof = len(y0) - 3
        parts = {}
        for kind in dict.fromkeys(rows):
            m = np.array([x == kind for x in rows])
            parts[kind] = {"chi2": float(chi_rows[m].sum()), "redundancy": float(np.trace(R[np.ix_(m, m)]))}
        chi2 = float(r @ W @ r)
        n_m = n0 - theta[1] * eu - theta[2] * ev
        n_m /= np.linalg.norm(n_m)
        self.normals[alias] = n_m
        self.ref_points[alias] = a + theta[0] * n0
        self.weights[alias] = np.zeros(len(mine))
        self.consistency[alias] = {
            "outward": "unknown" if ph is None or ph.outward is None else ph.outward_source,
            "chi2": chi2, "dof": dof, "chi2_limit": _chi2_quantile(dof) if dof > 0 else None,
            "one_face": bool(dof <= 0 or chi2 <= _chi2_quantile(dof)), "mode": mode, "by_kind": parts,
            "residuals": {"rows": rows, "values": r.tolist()}, "at": a.tolist(), "llp_vs_photo": self._vs_photo(alias, mine, g),
            "max_angle_deg": max([float(np.degrees(np.arccos(min(1.0, abs(float(o.n_world @ n0)))))) for o in mine] or [0.0]),
        }

    def _outward(self, alias: str) -> np.ndarray:
        return np.zeros(3)

    def _vs_photo(self, alias: str, mine: list, g: dict) -> list:
        """Each LLP plane against the photogrammetry plane (less the thickness): its height above it at the
        stickers' centroid (mm, along n0) and the angle between them (mrad)."""
        ph = self.photo.get(alias)
        if ph is None:
            return []
        c = ph.points.mean(axis=0)
        th0 = g["photo_gain"] @ ((ph.points - g["a"]) @ g["n0"])
        uc, vc = float((c - g["a"]) @ g["eu"]), float((c - g["a"]) @ g["ev"])
        h_ph = th0[0] - ph.thickness_mm + th0[1] * uc + th0[2] * vc
        n_ph = g["n0"] - th0[1] * g["eu"] - th0[2] * g["ev"]
        n_ph /= np.linalg.norm(n_ph)
        out = []
        for o in mine:
            den = float(o.n_world @ g["n0"])
            h = float(o.n_world @ (o.c_world - g["a"] - uc * g["eu"] - vc * g["ev"])) / den
            out.append({"scan": o.scan, "group": o.face.group, "height_mm": h - h_ph,
                        "angle_mrad": float(np.arccos(min(1.0, abs(float(o.n_world @ n_ph))))) * 1e3})
        return out

    def _steps(self) -> np.ndarray:
        return np.r_[np.tile([1e-7, 1e-7, 1e-7, 1e-4, 1e-4, 1e-4], len(self.scans)),
                     np.tile([1e-4, 1e-7, 1e-7], len(self.obs)), np.full(self.n_photo, 1e-4)]

    def pose_block(self, pose: PoseCovariance | None = None) -> np.ndarray:
        """The scans' twist covariance (registered scans in :attr:`scans` order); blocks between scans
        zeroed when ``include_cross`` is off."""
        pose = pose or self.pose
        k = len(self.scans)
        C = np.zeros((6 * k, 6 * k))
        for i, a in enumerate(self.scans):
            for j, b in enumerate(self.scans):
                if i != j and not self.include_cross:
                    continue
                ca, cb = pose.scan_columns.get(a), pose.scan_columns.get(b)
                if ca is None or cb is None:
                    continue
                C[6 * i:6 * i + 6, 6 * j:6 * j + 6] = pose.covariance[ca:ca + 6, cb:cb + 6]
        return 0.5 * (C + C.T)

    def fit_block(self) -> np.ndarray:
        """Per observation [offset, tilt a1, tilt a2]: its offset variance and tilt covariance."""
        m = len(self.obs)
        F = np.zeros((3 * m, 3 * m))
        for k, o in enumerate(self.obs):
            F[3 * k, 3 * k] = o.fit_var
            F[3 * k + 1:3 * k + 3, 3 * k + 1:3 * k + 3] = o.tilt_cov
        return F

    def planes(self, z: np.ndarray | None = None) -> dict[str, Plane]:
        """Every face as a registered-frame plane for the variables ``z`` (None: nominal)."""
        z = np.zeros(self.size) if z is None else np.asarray(z, dtype=np.float64)
        o0 = self.pose.origin
        col = {s: 6 * i for i, s in enumerate(self.scans)}
        out = {}
        for alias in self.faces:
            if alias in self.gls:
                g = self.gls[alias]
                th = g["K"] @ self._gls_y(alias, z)
                n = g["n0"] - th[1] * g["eu"] - th[2] * g["ev"]
                n = n / np.linalg.norm(n)
                out[alias] = Plane(n, -float(n @ (g["a"] + th[0] * g["n0"])))
                continue
            ns, offs = [], []
            for k, o in enumerate(self.obs):
                if o.alias != alias:
                    continue
                n, c = self._obs_plane(k, z, col, o0)
                ns.append(n)
                offs.append(c)
            ref = self.normals[alias]
            ns = [n if n @ ref >= 0 else -n for n in ns]
            n = np.sum(ns, axis=0)
            n /= np.linalg.norm(n)
            off = float(sum(w * float(n @ c) for w, c in zip(self.weights[alias], offs)))
            out[alias] = Plane(n, -off)
        return out
