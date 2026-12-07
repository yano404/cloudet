"""Reduction across the scans of a multi-scan project, with 1σ.

A recipe face that names a scan (``"scan": id``) or several (``"scans": [...]``,
one physical face seen by each) is read from that scan's groups of a phase
(Measure by default) in the scan's frame, moved into the registered frame by
``transforms.json``, and the faces seen by several scans are merged (GLS with
the registration's pose covariance, cross-blocks included). The rest of the
recipe (construct, frame, measures) runs unchanged on those planes.

Every result gets a 1σ by linear propagation of

* the scan poses' posterior covariance (``covariance.npz``, its blocks between
  scans included): the **scan connection**;
* each observed face's offset error along its normal, σ_surface² + σ_point²/N (surface error is
  not reduced by the number of points): the **plane fit**;

and, when the registration uses photogrammetry, the **photogrammetry** share
of the connection (what a perfect photogrammetry would remove). The Jacobian
of every output with respect to the scan twists and the fit errors is taken
by central differences of the whole recipe; the two parts add up.

Face fits are never redone: a new registration only recomputes the
reduction. The result records which registration it used
(:func:`reduction_registration_stale`).
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

from cloudet.core.plane import Plane
from cloudet.registration.faces import FacePlane, load_face_planes
from cloudet.registration.propagate import (
    PlaneObservation,
    PoseCovariance,
    observation_offset_covariance,
    load_pose_covariance,
    lone_scan,
    register_plane,
)

__all__ = [
    "SIGN_OPS",
    "named_face_plane",
    "sign_dependent_faces",
    "FaceObservation",
    "ReductionInputs",
    "MultiScanModel",
    "Uncertainty",
    "reduction_registration_stale",
    "registration_record",
    "source_digest",
    "prepare_multiscan_inputs",
    "reduce_observations",
    "run_multiscan_reduction",
    "scan_face_specs",
    "suggest_face_merges",
]

PARTS = ("total", "connection", "fit")


# --------------------------------------------------------------------------- recipe


def named_face_plane(root: str | Path, name: str, *, params=None, plane: int = 0) -> tuple[Plane, dict]:
    """The named face (``measure/faces.json``) as one registered-frame plane: its members merged by GLS with
    the registration's covariance (as a version-3 face with ``scans``), and its record with the 1σ.
    ``plane`` k ≥ 1: its plane pk (stage 4)."""
    from cloudet.project.schema import MULTISCAN_RECIPE_VERSION, plane_from_json
    from cloudet.registration.named_faces import face_spec, load_faces

    spec = face_spec(load_faces(root), name, plane)
    res = run_multiscan_reduction(root, {"version": MULTISCAN_RECIPE_VERSION, "units": "mm", "faces": {name: spec},
                                         "construct": [], "export": [name]}, params=params)
    rec = res.planes[name]
    return plane_from_json(rec), rec


def _pick_checks(model: "MultiScanModel", alias: str, resolved: list, pose: PoseCovariance) -> dict:
    """Each scan's pick of ``alias`` checked for points of something else (registration.pick_check, D85):
    against the photogrammetry face plane when the face has one, else against the bulk of its own points."""
    from cloudet.registration.pick_check import pick_check

    plane = None
    if alias in model.gls and alias in model.photo:
        g, ph = model.gls[alias], model.photo[alias]
        th = g["photo_gain"] @ ((ph.points - g["a"]) @ g["n0"])
        n = g["n0"] - th[1] * g["eu"] - th[2] * g["ev"]
        plane = (n, g["a"] + (th[0] - ph.thickness_mm) * g["n0"])
    out = {}
    for r in resolved:
        T = pose.transforms.get(r.face.scan)
        if T is None or r.points is None:
            continue
        X = np.asarray(r.points, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]
        out[r.face.scan] = pick_check(X, plane=plane)
    return out


def scan_face_specs(recipe: dict) -> dict[str, list[dict]] | None:
    """The faces of ``recipe`` that name scans, as ``{alias: [observation spec, ...]}``; None when
    no face names a scan (a single-scan recipe: unchanged path). Mixing faces with and without a
    scan, or naming a scan for a cylinder or circle, is an error."""
    faces = recipe.get("faces") or {}
    named = {a: s for a, s in faces.items() if isinstance(s, dict) and ("scan" in s or "scans" in s
                                                                      or s.get("photogrammetry"))}
    if not named:
        return None
    from cloudet.project.schema import MULTISCAN_RECIPE_VERSION

    if int(recipe.get("version", 1)) < MULTISCAN_RECIPE_VERSION:
        raise ValueError(f"faces {sorted(named)} name scans: such a recipe is version {MULTISCAN_RECIPE_VERSION} "
                         f"(older cloudet must refuse it), not {recipe.get('version', 1)}")
    if len(named) != len(faces):
        plain = sorted(set(faces) - set(named))
        raise ValueError(f"faces {plain} name no scan while others do: in a multi-scan recipe every face names "
                         "its scan(s) (they are in the registered frame)")
    out: dict[str, list[dict]] = {}
    for alias, spec in named.items():
        kind = str(spec.get("kind", "plane")).lower()
        if kind not in ("", "plane", "face"):
            raise ValueError(f"faces.{alias}: only planes can name scans so far (kind={kind!r})")
        if "scan" in spec and "scans" in spec:
            raise ValueError(f"faces.{alias}: give scan or scans, not both")
        obs = [spec] if "scan" in spec else list(spec.get("scans") or [])
        if not obs and not spec.get("photogrammetry"):
            raise ValueError(f"faces.{alias}: scans is empty")
        parsed = []
        for k, o in enumerate(obs):
            if not isinstance(o, dict) or not o.get("scan"):
                raise ValueError(f"faces.{alias}: observation {k} needs a scan")
            if o.get("name") is None:
                raise ValueError(f"faces.{alias}: observation {k} needs the group's name")
            ph = o.get("phase")
            if ph is not None and ph not in ("register", "measure"):
                raise ValueError(f"faces.{alias}: observation {k}: phase must be register or measure, not {ph!r}")
            parsed.append({"scan": str(o["scan"]), "name": str(o["name"]), "plane_index": int(o.get("plane_index", 0)),
                           "phase": ph})
        seen = [(p["scan"], p["phase"], p["name"], p["plane_index"]) for p in parsed]
        if len(set(seen)) != len(seen):
            raise ValueError(f"faces.{alias}: an observation is listed twice")
        out[str(alias)] = parsed
    return out


@dataclass(frozen=True)
class FaceObservation:
    """One fitted plane with its inlier points, both in the scan frame."""

    face: FacePlane
    points: np.ndarray
    phase: str

    @property
    def key(self) -> str:
        """The source label, qualified by its phase outside Measure."""
        return self.face.label if self.phase == "measure" else f"{self.phase}:{self.face.label}"


def _resolve(root: Path, specs: dict[str, list[dict]], phase: str, unsaved: dict | None = None
             ) -> tuple[dict[str, list[FaceObservation]], dict]:
    """Each observation's fitted plane, from its phase's groups (``phase``: for observations naming
    none), by the single-scan rules: a group name used twice in a scan is refused, the plane is
    matched by its index; a plane without its inlier indices is refused (its centre, point count and
    lever arms would be the whole group's). ``unsaved``: (scan, phase, name, plane_index) → (FacePlane, inlier
    points) of planes not saved yet, taken instead of the groups on disk (Measure's Fit before Save All, D95)."""
    from cloudet.project.group_files import scan_group_files
    from cloudet.registration.faces import face_planes, scan_groups_dir

    for obs in specs.values():
        for o in obs:
            if o.get("phase") is None:
                o["phase"] = phase
    unsaved = unsaved or {}
    wanted = {(o["scan"], o["phase"], o["name"]) for obs in specs.values() for o in obs
              if (o["scan"], o["phase"], o["name"], o["plane_index"]) not in unsaved}
    sources: dict[tuple[str, str, str], list[Path]] = {}
    unreadable: dict[tuple[str, str], list] = {}
    for scan, ph in {(s_, p_) for s_, p_, _n in wanted}:
        found, bad = scan_group_files(scan_groups_dir(root, scan, ph).parent)
        unreadable[(scan, ph)] = bad
        for g in found:
            sources.setdefault((scan, ph, str(g.doc.get("name", f"G{g.doc.get('group_id')}"))), []).append(g.source)
    for key in wanted:
        if len(sources.get(key, [])) > 1:
            raise ValueError(f"{key[0]} ({key[1]}) has {len(sources[key])} groups named {key[2]!r}: rename one")
    planes = {}
    for ph in {p_ for _s, p_, _n in wanted}:
        for p, pts, known in face_planes(root, ph):
            planes[(p.scan, ph, p.group, p.plane_index)] = (p, known, pts)
    out: dict[str, list[FaceObservation]] = {}
    files = {}
    for alias, obs in specs.items():
        got = []
        for o in obs:
            mine = unsaved.get((o["scan"], o["phase"], o["name"], o["plane_index"]))
            if mine is not None:
                observation = FaceObservation(mine[0], mine[1], o["phase"])
                got.append(observation)
                files[observation.key] = ["(not saved)", None]
                continue
            hit = planes.get((o["scan"], o["phase"], o["name"], o["plane_index"]))
            if hit is None:
                bad = unreadable.get((o["scan"], o["phase"]))
                why = f"; {len(bad)} group file(s) of {o['scan']} cannot be read" if bad else ""
                raise KeyError(f"faces.{alias}: no fitted plane {o['plane_index']} of group {o['name']!r} "
                               f"in {o['scan']} ({o['phase']}){why}")
            if not hit[1]:
                raise ValueError(f"faces.{alias}: {hit[0].label} has no inlier indices (fit it again)")
            observation = FaceObservation(hit[0], hit[2], o["phase"])
            got.append(observation)
            path = sources[(o["scan"], o["phase"], o["name"])][0]
            files[observation.key] = [str(path.relative_to(root)), source_digest(path)]
        out[alias] = got
    return out, files


# --------------------------------------------------------------------------- model


DEFAULT_MAX_TILT_REGIONS = 9  # as 3 × 3: more regions are not counted as independent (a face warps as a whole)
MIN_REGIONS_MEASURED = 6  # regions needed to measure their scatter (K − 3 ≥ 3 degrees of freedom)


def _face_axes(plane: FacePlane) -> tuple[np.ndarray, np.ndarray, float, float]:
    a1 = plane.corners[1] - plane.corners[0]
    a2 = plane.corners[3] - plane.corners[0]
    L1, L2 = float(np.linalg.norm(a1)), float(np.linalg.norm(a2))
    return a1 / L1, a2 / L2, L1, L2


def face_tilt_covariance(points: np.ndarray, plane: FacePlane, *, region_mm: float, face_sigma_mm: float,
                         min_points: int = 50,
                         max_regions: int | None = DEFAULT_MAX_TILT_REGIONS) -> tuple[np.ndarray, dict]:
    """The 2 × 2 covariance (rad²) of a face's tilt about its in-plane axes ``a1``, ``a2`` (the long
    and short sides of its inlier extent), as ``evaluate-faces --estimate-delta`` sees a face: cut
    into regions of ``region_mm`` (at least 2 along each side), each region's mean offset has an
    error of variance v + σ²/N_k independent between regions; the tilt is that of a plane fitted
    to the regions' offsets (GLS; its covariance (AᵀWA)⁻¹, A = [1, u_k, v_k] about the centroid).
    v is the regions' measured scatter about the face's own plane (K − 3 degrees of freedom, less
    the point noise; clipped at 0) when there are at least MIN_REGIONS_MEASURED regions, else σ_surface².
    At most ``max_regions`` regions count as independent: with K above it the covariance is scaled
    by K / max_regions (as many regions' worth; None: no cap). Until detector faces show how their
    errors correlate, this keeps large faces from a tilt error that shrinks with their size."""
    pts = np.asarray(points, dtype=np.float64)
    n, c = plane.normal, plane.center
    a1, a2, L1, L2 = _face_axes(plane)
    n1 = max(2, int(round(L1 / float(region_mm))))
    n2 = max(2, int(round(L2 / float(region_mm))))
    q = pts - plane.corners[0]
    s1, s2 = q @ a1, q @ a2
    h = (pts - c) @ n
    A_pts = np.c_[np.ones(len(pts)), s1, s2]
    coef, *_ = np.linalg.lstsq(A_pts, h, rcond=None)
    r = h - A_pts @ coef
    cell = np.clip((s1 / L1 * n1).astype(int), 0, n1 - 1) * n2 + np.clip((s2 / L2 * n2).astype(int), 0, n2 - 1)
    u0, v0 = float((c - plane.corners[0]) @ a1), float((c - plane.corners[0]) @ a2)
    rows, offs, counts = [], [], []
    for k in range(n1 * n2):
        m = cell == k
        if int(m.sum()) >= min_points:
            rows.append([1.0, float(s1[m].mean()) - u0, float(s2[m].mean()) - v0])
            offs.append(float(r[m].mean()))
            counts.append(int(m.sum()))
    K = len(rows)
    sigma_point = float(plane.sigma_point_mm)
    info = {"n_regions": K, "region_mm": float(region_mm)}
    if K < 3:
        raise ValueError(f"{plane.label}: {K} region(s) of {region_mm:g} mm with {min_points}+ points: its tilt "
                         "cannot be estimated")
    noise = sigma_point ** 2 / np.asarray(counts, dtype=np.float64)
    if K >= MIN_REGIONS_MEASURED:
        v = max(float(np.sum(np.square(offs))) / (K - 3) - float(noise.mean()), 0.0)
        info.update(source="regions", region_sigma_mm=float(np.sqrt(v)))
    else:
        v = float(face_sigma_mm) ** 2
        info.update(source="delta", region_sigma_mm=float(face_sigma_mm))
    A = np.asarray(rows)
    W = np.diag(1.0 / (v + noise))
    cov = np.linalg.inv(A.T @ W @ A)[1:, 1:]
    cov = 0.5 * (cov + cov.T)
    counted = K if max_regions is None else min(K, int(max_regions))
    if counted < K:
        cov = cov * (K / counted)
    info["counted_regions"] = counted
    info["tilt_urad"] = [float(np.sqrt(max(x, 0.0))) * 1e6 for x in np.diag(cov)]
    return cov, info


MAX_MERGE_ANGLE_DEG = 2.0
CHI2_PROBABILITY = 0.999


def _chi2_quantile(dof: int, z: float = 3.090) -> float:
    """Wilson–Hilferty approximation of the χ² quantile (z: the normal quantile; 3.09 ↔ 0.999)."""
    k = float(dof)
    return k * (1.0 - 2.0 / (9.0 * k) + z * np.sqrt(2.0 / (9.0 * k))) ** 3


def _consistency(alias: str, mine: list, h: np.ndarray, C: np.ndarray, at: np.ndarray) -> dict:
    """Whether the observations merged as one face agree: their normals within MAX_MERGE_ANGLE_DEG
    and their heights at one common point ``at`` (``h``: each observation's plane there, along the merged
    normal; ``C``: their covariance with every observation's offset and tilt error and the poses), χ² with
    m − 1 degrees of freedom below its 0.999 quantile. One point for all, not each at its own centre: planes
    a little apart in angle are compared where they are compared, the tilts' lever arms in C (D69). A wrong
    merge (another face, a plate's other side) would otherwise only shrink the 1σ. Refused with the
    numbers; kept in the result when accepted."""
    if len(mine) < 2:
        return {}
    ref = mine[0].n_world
    angles = [float(np.degrees(np.arccos(min(1.0, abs(float(o.n_world @ ref)))))) for o in mine[1:]]
    W = np.linalg.pinv(C)
    one = np.ones(len(mine))
    w = W @ one / float(one @ W @ one)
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
    outward_source: str = "stickers"  # "stickers" (the registration's sticker observations) or "shape" (D86)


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
    deltas: dict = field(default_factory=dict)  # face → its surface error (mm; none: face_sigma_mm), stage 2 (D73)
    llp: dict = field(default_factory=dict)  # face → "full" | "position": how its LLP planes are used (D74)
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
                # Only where a result depends on it (offset, rotate, the frame: sign_dependent_faces), D63.
                matters = self.sign_faces is None or alias in self.sign_faces
                if matters and (Plane(p.normal, 0.0).normal @ p.normal) * (Plane(r.normal, 0.0).normal @ r.normal) < 0:
                    raise ValueError(f"faces.{alias}: {p.label}'s normal changes sign convention in the registered "
                                     "frame; offsets and rotations of the recipe would reverse (not supported yet)")
                R = self.pose.transforms[p.scan][:3, :3]
                a1, a2, _L1, _L2 = _face_axes(p)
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
            if alias in self.photo:  # position only needs the photogrammetry plane for the direction (D74)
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
            w = W @ one / float(one @ W @ one)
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
            pts.append(np.asarray(o.face.corners, dtype=np.float64) @ T[:3, :3].T + T[:3, 3])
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
        registration too (D71); zeros when not included or not known."""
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
        """A face merged by GLS of plane parameters θ = (height at a, slope u, slope v) along n0 (D72):
        observations its LLP planes (full: θ each; position only: the height at each plane's centre) and its
        photogrammetry plane, with their full covariance (poses, fits, points, thickness, and the poses'
        covariance with the points). The gain is fixed at the nominal values (linear propagation)."""
        ph = self.photo.get(alias)
        mode = self.llp.get(alias, "full")
        pts = [np.asarray(ph.points)] if ph is not None else []
        for o in mine:
            T = self.pose.transforms[o.scan]
            pts.append(np.asarray(o.face.corners, dtype=np.float64) @ T[:3, :3].T + T[:3, 3])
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


# --------------------------------------------------------------------------- outputs


def _perp(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


@dataclass
class _Layout:
    """Which rows of the output vector belong to what, and the nominal geometry they are measured on."""

    rows: dict[tuple[str, str], slice] = field(default_factory=dict)  # (kind, id) -> rows
    nominal: dict[tuple[str, str], tuple] = field(default_factory=dict)
    size: int = 0

    def add(self, key, n, nominal) -> None:
        self.rows[key] = slice(self.size, self.size + n)
        self.nominal[key] = nominal
        self.size += n


def _layout(session, ref_points: dict[str, np.ndarray]) -> _Layout:
    lay = _Layout()
    centre = np.mean(list(ref_points.values()), axis=0) if ref_points else np.zeros(3)
    for eid in session.ids():
        kind = session.kind_of(eid)
        if kind == "plane":
            pl = session.plane(eid)
            p = ref_points.get(eid)
            if p is None:  # a constructed plane: measured at the projection of the faces' centre
                p = centre - pl.signed_distances(centre[None])[0] * pl.normal
            lay.add(("plane", eid), 3, (pl.normal.copy(), np.asarray(p, float), *_perp(pl.normal)))
        elif kind == "line":  # measured where the faces are, not at its point nearest the frame's origin
            ln = session.line(eid)
            d = np.asarray(ln.direction, float)
            d = d / np.linalg.norm(d)
            q = np.asarray(ln.point, float)
            q = q + float((centre - q) @ d) * d
            lay.add(("line", eid), 4, (q, d, *_perp(d)))
        elif kind == "point":
            lay.add(("point", eid), 3, (np.asarray(session.point(eid), float),))
    frame = session.rigid_frame()
    if frame is not None:  # the aligned frame is built from the faces too: it moves with them
        for (kind, eid), nom in list(lay.nominal.items()):
            if kind == "plane":
                pl = frame.apply_plane(session.plane(eid))
                lay.add(("aligned_plane", eid), 3, (pl.normal.copy(), frame.apply_points(nom[1]), *_perp(pl.normal)))
            elif kind == "line":
                d = frame.apply_direction(nom[1])
                lay.add(("aligned_line", eid), 4, (frame.apply_points(nom[0]), d, *_perp(d)))
        for eid in session.ids(kind="point"):
            lay.add(("aligned_point", eid), 3, ())
    for m in session.measures:
        lay.add(("measure", str(m["id"])), 1, ())
    return lay


def _outputs(session, lay: _Layout) -> np.ndarray:
    y = np.zeros(lay.size)
    measures = {str(m["id"]): m for m in session.measures}
    frame = None
    for (kind, eid), rows in lay.rows.items():
        nom = lay.nominal[(kind, eid)]
        if kind.startswith("aligned_") and frame is None:
            frame = session.rigid_frame()
        if kind in ("plane", "aligned_plane"):
            n0, p, t1, t2 = nom
            pl = session.plane(eid) if kind == "plane" else frame.apply_plane(session.plane(eid))
            n, d = pl.normal, pl.d
            if n @ n0 < 0:
                n, d = -n, -d
            y[rows] = [float(n @ p + d), float(n @ t1), float(n @ t2)]
        elif kind in ("line", "aligned_line"):
            p0, d0, u1, u2 = nom
            ln = session.line(eid) if kind == "line" else frame.apply_line(session.line(eid))
            d = np.asarray(ln.direction, float)
            d = d / np.linalg.norm(d)
            if d @ d0 < 0:
                d = -d
            q = np.asarray(ln.point, float)
            q = q + float((p0 - q) @ d) * d  # the perturbed line's point nearest the nominal one
            y[rows] = [float((q - p0) @ u1), float((q - p0) @ u2), float(d @ u1), float(d @ u2)]
        elif kind == "point":
            y[rows] = session.point(eid)
        elif kind == "aligned_point":
            y[rows] = session.rigid_frame().apply_points(session.point(eid))
        else:
            y[rows] = session.evaluate_measure(measures[eid])["value"]
    return y


# --------------------------------------------------------------------------- propagation


@dataclass
class Uncertainty:
    """Covariances of the outputs: per part (``total``, ``connection``, ``fit``, ``photogrammetry``)."""

    layout: _Layout
    cov: dict[str, np.ndarray]
    units: dict = field(default_factory=dict)  # measures: their unit (mm, deg)
    unstable: set = field(default_factory=set)  # outputs not differentiable here (a fold or a sign flip)

    def block(self, part: str, key) -> np.ndarray:
        r = self.layout.rows[key]
        return self.cov[part][r, r]


SIGN_OPS = frozenset({"offset", "rotate_plane_about_line", "rotate_point_about_line", "rotate_line_about_line"})


def sign_dependent_faces(recipe: dict) -> frozenset:
    """The faces of ``recipe`` whose normal's sign changes a result: those an offset or a rotation (or the
    frame) is built from, directly or through other steps. An intersection, a mid-plane, a distance or an
    angle (folded) does not depend on it."""
    from cloudet.reduction.session import _frame_ref_ids, _step_operand_ids

    faces = set((recipe.get("faces") or {}).keys())
    reads = {str(st["id"]): _step_operand_ids(st) for st in recipe.get("construct") or [] if "id" in st}
    todo = set()
    for st in recipe.get("construct") or []:
        if str(st.get("op")) in SIGN_OPS:
            todo |= _step_operand_ids(st)
    if recipe.get("frame"):
        todo |= _frame_ref_ids(recipe["frame"])
    seen: set[str] = set()
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        todo |= reads.get(k, set())
    return frozenset(seen & faces)


def _session_for(recipe: dict, planes: dict[str, Plane], records: dict[str, dict]):
    from cloudet.reduction.session import ReductionSession

    sess = ReductionSession()
    sess.apply_recipe(copy.deepcopy(recipe), bind_face=lambda alias, _spec: (planes[alias], records[alias], None))
    return sess


def _propagate(recipe, model: MultiScanModel, records, perfect: PoseCovariance | None) -> tuple:
    nominal = _session_for(recipe, model.planes(), records)
    lay = _layout(nominal, model.ref_points)
    y0 = _outputs(nominal, lay)
    steps = model._steps()
    J = np.zeros((lay.size, model.size))
    kinked = np.zeros(lay.size, dtype=bool)
    for k in range(model.size):
        dz = np.zeros(model.size)
        dz[k] = steps[k]
        yp = _outputs(_session_for(recipe, model.planes(dz), records), lay)
        ym = _outputs(_session_for(recipe, model.planes(-dz), records), lay)
        J[:, k] = (yp - ym) / (2.0 * steps[k])
        fwd, bwd = (yp - y0) / steps[k], (y0 - ym) / steps[k]
        noise = 1e-11 * (np.abs(y0) + 1.0) / steps[k]  # rounding of the outputs, seen through the step
        kinked |= np.abs(fwd - bwd) > 1e-2 * (np.abs(fwd) + np.abs(bwd)) + noise
    n0, n1 = model.n_pose, model.n_pose + model.n_fit
    Jx, Je, Jp = J[:, :n0], J[:, n0:n1], J[:, n1:]
    conn = Jx @ model.pose_block() @ Jx.T
    fit = Je @ model.fit_block() @ Je.T
    cov = {"connection": conn, "fit": fit, "total": conn + fit}
    if model.n_photo:  # the photogrammetry planes' points and thickness, and their covariance with the poses
        X = Jx @ model.cross_block() @ Jp.T
        cov["photo_plane"] = Jp @ model.photo_block() @ Jp.T
        cov["cross"] = X + X.T
        cov["total"] = conn + fit + cov["photo_plane"] + cov["cross"]
    if perfect is not None:
        cov["photogrammetry"] = conn - Jx @ model.pose_block(perfect) @ Jx.T
    units = {("measure", str(m["id"])): nominal.evaluate_measure(m)["unit"] for m in nominal.measures}
    unstable = {key for key, rows in lay.rows.items() if kinked[rows].any()}
    return nominal, Uncertainty(lay, cov, units, unstable), y0


FOLDS = {"angle_planes": (0.0, 90.0), "angle_lines": (0.0, 90.0), "angle_line_plane": (0.0, 90.0),
         "distance_point_plane": (0.0,), "distance_point_line": (0.0,), "distance_points": (0.0,)}


def _sigma_of(unc: Uncertainty, key, value: float | None = None, op: str | None = None) -> dict:
    """The 1σ of an entity or measure and its parts. Plane: its offset at ``reference_point`` (+ its
    tilt); line: perpendicular to it at its reference point; point: along its largest axis (+ per
    axis); measure: its value. For lines and points the parts are taken along the total's largest
    direction, so total² = connection² + fit² for every kind; photogrammetry is a share of the
    connection (a difference of variances). ``covariance`` is the total in the entity's local basis
    (plane: offset, tilt u, tilt v; line: perpendicular u, v, tilt u, v; point: x, y, z)."""
    kind = key[0].replace("aligned_", "")
    unit = unc.units.get(key, "mm")
    if key in unc.unstable:
        return {f"total_{unit}": None, "note": "not differentiable here (a folded value such as an angle at 0° or "
                                                "90°, or a sign convention flipping): no 1σ"}
    head = {"plane": 1, "line": 2, "point": 3, "measure": 1}[kind]
    T = unc.block("total", key)
    vals, vecs = np.linalg.eigh(T[:head, :head])
    v = vecs[:, -1]
    out: dict = {}
    for part in ("total", "connection", "fit", "photogrammetry", "photo_plane", "cross"):
        if part not in unc.cov:
            if part not in ("photo_plane", "cross"):
                out[f"{part}_{unit}"] = None
            continue
        B = unc.block(part, key)[:head, :head]
        val = float(v @ B @ v)
        # the cross part is a covariance (it may lower the total): its sign kept, as ±√|·|
        out[f"{part}_{unit}"] = float(np.sign(val) * np.sqrt(abs(val))) if part == "cross" else float(np.sqrt(max(val, 0.0)))
    if kind in ("plane", "line"):
        out["tilt_urad"] = float(np.sqrt(max(np.linalg.eigvalsh(T[head:, head:]).max(), 0.0))) * 1e6
    if kind == "point":
        out["axes_mm"] = [float(np.sqrt(max(x, 0.0))) for x in np.diag(T)]
    if kind != "measure":
        out["covariance"] = T.tolist()
        out["covariance_parts"] = {part: unc.block(part, key).tolist() for part in ("connection", "fit", "photogrammetry",
                                                                                    "photo_plane", "cross")
                                   if part in unc.cov}
    sig = out[f"total_{unit}"]
    if op in FOLDS and value is not None and any(abs(value - f) < 3.0 * sig for f in FOLDS[op]):
        out["note"] = "within 3σ of where the value folds (|·| or [0, 90°]): its distribution is not normal"
    return out


# --------------------------------------------------------------------------- registration record


def source_digest(path: Path) -> str | None:
    """The content digest of a saved reduction input, if it is readable."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def registration_record(root: str | Path) -> dict:
    """What registration a reduction used: transforms.json's date and both files' hashes."""

    reg = Path(root) / "registration"
    try:
        created = json.loads((reg / "transforms.json").read_text(encoding="utf-8")).get("created")
    except (OSError, ValueError):
        created = None
    return {"created": created, "transforms_sha256": source_digest(reg / "transforms.json"),
            "covariance_sha256": source_digest(reg / "covariance.npz")}


def reduction_registration_stale(geometry: dict, root: str | Path) -> str | None:
    """Why a geometry.json made across scans no longer matches the project, or None: its registration
    changed, or a group it used was saved again (a refit). A geometry.json without these records
    (single scan) is never stale."""
    unc = (geometry.get("uncertainty") or {}) if isinstance(geometry, dict) else {}
    used = unc.get("registration")
    if not used:
        return None
    root = Path(root)
    changed = [label for label, (rel, sha) in (unc.get("groups") or {}).items() if source_digest(root / rel) != sha]
    if changed:
        return f"groups saved again since: {', '.join(changed)}; run cloudet reduce again"
    sources = unc.get("face_sources") or {}
    changed = [label for label, (rel, sha) in sources.items() if source_digest(root / rel) != sha]
    if changed:
        return f"face sources changed since: {', '.join(changed)}; run cloudet reduce again"
    now = registration_record(root)
    if used.get("transforms_sha256") is None:  # made without a registration (one scan, held fixed)
        if now["transforms_sha256"] is not None:
            return f"a registration was made since ({now['created']}); run cloudet reduce again"
        lone = unc.get("lone_scan")
        if lone is not None and lone_scan(root) != lone:
            return f"the scan held fixed ({lone}) is no longer the project's only enabled scan; run cloudet reduce again"
        return None
    if now["transforms_sha256"] is None:
        return "the project has no registration any more (transforms.json missing)"
    if (used.get("transforms_sha256"), used.get("covariance_sha256")) != (now["transforms_sha256"], now["covariance_sha256"]):
        return (f"the registration changed since (used {used.get('created')}, now {now['created']}); "
                "run cloudet reduce again")
    return None


# --------------------------------------------------------------------------- entry points


def _accepted_edge_pairs(root: Path, params) -> set[frozenset]:
    """The scan pairs whose ICP edge the adjustment in use used."""
    from cloudet.registration.run import edge_pairs_in_use

    return edge_pairs_in_use(root, params)


def _fresh_thinned_cloud(root: Path, scan: str, voxel_mm: float) -> np.ndarray | None:
    """A scan's thinned cloud from its cache when it is of the scan's cloud as it is now (its
    record matches), else None (no cache, an older cloud's, unreadable: the check is skipped)."""
    import json

    from cloudet.registration.edge_cache import same_cloud, scan_cloud_identity
    from cloudet.registration.scans import load_scans

    cache = root / "scans" / scan / "cache"
    npy, meta = cache / f"register_v{voxel_mm:g}.npy", cache / f"register_v{voxel_mm:g}.json"
    try:
        s = next(x for x in load_scans(root).scans if x.id == scan)
        if not same_cloud(json.loads(meta.read_text(encoding="utf-8")), scan_cloud_identity(root, s), root, s):
            return None
        return np.load(npy)
    except (OSError, ValueError, StopIteration, AttributeError):
        return None


def _icp_overlap_warnings(root: Path, params, resolved: dict, pose: PoseCovariance) -> list[str]:
    """Faces whose surface error is also in an accepted ICP edge (the model counts it twice, so their
    1σ may be optimistic; how to treat it is decided once detector faces are measured): a face merged
    over two scans with an accepted edge, or a face where the other scan's thinned cloud of an
    accepted edge lies (from its cache, when there is one: a fifth of the face's points within the
    edges' overlap radius)."""
    from cloudet.registration.run import estimate_overlap

    pairs = _accepted_edge_pairs(root, params)
    if not pairs:
        return []
    out = []
    thinned: dict[str, np.ndarray | None] = {}

    def cloud_of(scan: str) -> np.ndarray | None:
        if scan not in thinned:
            pts = _fresh_thinned_cloud(root, scan, params.voxel_mm)
            T = pose.transforms.get(scan)
            thinned[scan] = None if pts is None or T is None else pts @ T[:3, :3].T + T[:3, 3]
        return thinned[scan]

    for alias, rs in resolved.items():
        scans = sorted({r.face.scan for r in rs})
        merged = [f"{a} and {b}" for i, a in enumerate(scans) for b in scans[i + 1:] if frozenset((a, b)) in pairs]
        if merged:
            out.append(f"faces.{alias}: merged over {', '.join(merged)}, whose ICP edge is accepted: the face's "
                       "surface error is in that edge too (the 1σ may be optimistic)")
        for r in rs:
            T = pose.transforms.get(r.face.scan)
            if T is None:
                continue
            pts = r.points[:: max(1, len(r.points) // 500)] @ T[:3, :3].T + T[:3, 3]
            for pair in sorted(pairs, key=sorted):
                if r.face.scan not in pair:
                    continue
                other = next(iter(pair - {r.face.scan}))
                if other in scans:
                    continue  # said above
                cloud = cloud_of(other)
                if cloud is not None and estimate_overlap(pts, cloud, params.overlap_mm) >= 0.2 * len(pts):
                    out.append(f"faces.{alias}: {r.face.label} lies in the overlap of the accepted ICP edge "
                               f"{r.face.scan}–{other}: its surface error is in that edge too (the 1σ may be optimistic)")
    return out


def _saved_perfect_photogrammetry(root: Path, reg: dict, pose: PoseCovariance) -> tuple[PoseCovariance | None, str]:
    """The perfect-photogrammetry pose covariance saved with this registration, or None and why."""
    from cloudet.registration.photo_share import load_perfect_photogrammetry_pose

    return load_perfect_photogrammetry_pose(root, reg, pose)


@dataclass(frozen=True)
class ReductionInputs:
    """Resolved observations and uncertainties for a geometry recipe.

    The keys of observations, face_sigmas and photo are the recipe's face IDs.
    The solver takes the same inputs for a saved fit and a fitted selection.
    """

    observations: dict[str, list[FaceObservation]]
    pose: PoseCovariance
    fixed: frozenset
    face_sigma_mm: float
    tilt_region_mm: float
    face_sigmas: dict[str, float]
    llp: dict
    photo: dict
    photo_cross: dict
    perfect: PoseCovariance | None
    source_project: str
    phase: str
    used: dict
    notes: list
    warnings: list


def _photo_faces(root: Path, fspecs: dict, faces: dict, reg: dict, pose: PoseCovariance, lone) -> tuple:
    """The faces' photogrammetry planes (``"photogrammetry": {"points", "thickness_mm", "thickness_sigma_mm"}``
    in their spec): the points moved into the registered frame by the registration's similarity, with their
    covariance as the registration weighted them, and the poses' covariance with them (covariance.npz's
    ``photo_cross``, D71; absent in an older file: none, said in the note)."""
    wanted = {a: s["photogrammetry"] for a, s in fspecs.items() if a in faces and isinstance(s, dict) and s.get("photogrammetry")}
    if not wanted:
        return {}, {}, ""
    from cloudet.registration.photogrammetry import load_photogrammetry

    if lone is not None:
        raise ValueError("a photogrammetry plane needs a registration with the photogrammetry (none: one scan, "
                         "never registered)")
    pts = load_photogrammetry(root)
    if pts is None:
        raise FileNotFoundError("the recipe uses photogrammetry planes but the project has no photogrammetry")
    sim = (reg.get("photogrammetry") or {}).get("similarity")
    if sim is None:
        raise ValueError("the registration does not relate the photogrammetry to the scans (adjust with it)")
    if (reg.get("reference") or {}).get("kind") != "photogrammetry":
        # in another frame the points are moved by the estimated similarity, whose uncertainty (and its
        # covariance with the poses) the planes would leave out (D77)
        raise ValueError("photogrammetry planes need the registration in the photogrammetry frame (Adjust with the "
                         "reference: photogrammetry)")
    M = float(sim.get("scale", 1.0)) * np.asarray(sim["rotation"], dtype=np.float64)
    t = np.asarray(sim["translation"], dtype=np.float64)
    names_used, cross, cov_used = [], None, None
    path = root / "registration" / "covariance.npz"
    with np.load(path, allow_pickle=False) as z:
        if "photo_cross" in z.files and z["photo_cross"].size:
            names_used = [str(x) for x in z["photo_names"]]
            cross, cov_used = np.asarray(z["photo_cross"]), np.asarray(z["photo_covariance"])
    scale = float(((reg.get("classes") or {}).get("photogrammetry") or {}).get("weight_scale") or 1.0)
    out, xc = {}, {}
    for alias, ps in wanted.items():
        names = [str(n) for n in ps.get("points") or []]
        P, C = [], np.zeros((3 * len(names), 3 * len(names)))
        for j, name in enumerate(names):
            pt = pts.get(name)
            if pt is None:
                raise KeyError(f"faces.{alias}: no photogrammetry point {name!r}")
            P.append(M @ np.asarray(pt.xyz, dtype=np.float64) + t)
            if name in names_used:
                i = names_used.index(name)
                Cj = cov_used[3 * i:3 * i + 3, 3 * i:3 * i + 3]
                for sid, c in pose.scan_columns.items():
                    blk = cross[c:c + 6, 3 * i:3 * i + 3] @ M.T
                    if np.any(blk):
                        xc[(sid, name)] = blk
            else:  # not in the adjustment: as given, over the class's weight scale; independent of the poses
                Cj = pts.covariance_of(pt) / scale
            C[3 * j:3 * j + 3, 3 * j:3 * j + 3] = M @ Cj @ M.T
        from cloudet.registration.sticker_faces import outward_normal

        outward, source = outward_normal(root, names, pose.transforms), "stickers"
        if outward is None:  # not from the observations: from the detector's shape (D86)
            from cloudet.registration.sticker_faces import shape_outward

            reg_pts = {p.name: M @ np.asarray(p.xyz, dtype=np.float64) + t for p in pts.points}
            outward, source = shape_outward(names, reg_pts), "shape"
        thickness = float(ps.get("thickness_mm", 0.285))
        thickness_sigma = float(ps.get("thickness_sigma_mm", 0.02))
        if outward is None and (thickness or thickness_sigma):
            raise ValueError(f"faces.{alias}: none of its stickers is matched to an observed sticker and its detector "
                             "has no other face's stickers, so the side they stand out to is unknown: match them, "
                             "or leave the photogrammetry out")
        out[alias] = PhotoFace(tuple(names), np.asarray(P), C, thickness, thickness_sigma, outward, source)
    note = ("photogrammetry planes: the poses' covariance with their points included" if cross is not None else
            "photogrammetry planes: this registration has no covariance of the poses with the points (adjust "
            "again): taken as independent")
    return out, xc, note


def prepare_multiscan_inputs(root: Path, recipe: dict, observations: dict[str, list[FaceObservation]], *,
                             phase: str, params, face_sigma_mm: float, provenance: dict) -> ReductionInputs:
    """Read the registration and photo uncertainties for already resolved face observations."""
    faces = {alias: [r.face for r in records] for alias, records in observations.items()}
    tpath = root / "registration" / "transforms.json"
    lone = lone_scan(root)
    if lone is not None:  # one scan and no registration: it is the frame, held fixed, known exactly
        reg = {"scans": {lone: {"fixed": True}}}
        pose = PoseCovariance(np.zeros((0, 0)), np.zeros(3), {}, {lone: np.eye(4)})
    else:
        try:
            reg = json.loads(tpath.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise FileNotFoundError(f"no readable registration ({tpath}): {e}") from e
        pose = load_pose_covariance(root)
        with np.load(root / "registration" / "covariance.npz", allow_pickle=False) as z:
            cov_id = str(z["adjustment_id"]) if "adjustment_id" in z.files else None
        if (cov_id is not None or reg.get("adjustment_id")) and cov_id != reg.get("adjustment_id"):
            raise ValueError("transforms.json and covariance.npz are of different adjustments (a save cut short?): "
                             "adjust again")
        if not np.allclose(np.asarray(reg.get("origin", pose.origin), float), pose.origin, atol=1e-6):
            raise ValueError("transforms.json and covariance.npz are of different adjustments (origins differ): "
                             "adjust again")
    fixed = frozenset(sid for sid, info in (reg.get("scans") or {}).items() if isinstance(info, dict) and info.get("fixed"))
    fspecs = recipe.get("faces") or {}
    deltas = {}
    for alias in faces:
        spec = fspecs.get(alias)
        if isinstance(spec, dict):
            sigma = spec.get("face_sigma_mm", spec.get("delta_mm"))
            if sigma is not None:
                deltas[alias] = float(sigma)
    llp = {a: str(fspecs[a]["llp"]) for a in faces if isinstance(fspecs.get(a), dict) and fspecs[a].get("llp")}
    photo, photo_cross, photo_note = _photo_faces(root, fspecs, faces, reg, pose, lone)
    notes = ([f"one scan ({lone}) and no registration: it is the frame, held fixed (transform the identity, "
              "no pose uncertainty)"] if lone is not None else [])
    if photo_note:
        notes.append(photo_note)
    shaped = sorted(a for a, ph in photo.items() if ph.outward_source == "shape")
    if shaped:
        notes.append("the stickers' outward side from the detector's shape (no matched sticker observation): "
                     + ", ".join(shaped))
    notes += ["1σ by linear propagation of the scan poses' covariance (with the blocks between scans) and each "
             "face's offset error σ_surface² + σ_point²/N along its normal; survey coordinates' 1σ are relative to the "
             "registration's fixed scan(s), aligned ones (when the recipe has a frame) to that frame",
             "plane fit: offset σ_surface² + σ_point²/N along the normal, and tilt from the face's regions (block_mm; "
             "their measured scatter, or surface error when too few to measure)"]
    perfect = None
    if (reg.get("photogrammetry") or {}).get("points"):
        perfect, why = _saved_perfect_photogrammetry(root, reg, pose)
        if why:
            notes.append(f"photogrammetry share not given: {why}")
    used = {"registration": registration_record(root), **({"lone_scan": lone} if lone is not None else {}), **provenance}
    warnings = _icp_overlap_warnings(root, params, observations, pose)
    return ReductionInputs(observations, pose, fixed, face_sigma_mm, float(params.icp_block_mm), deltas, llp,
                           photo, photo_cross, perfect, str(root.resolve()), phase, used, notes, warnings)


def _legacy_inputs(root: Path, recipe: dict, phase: str, params, unsaved) -> ReductionInputs:
    from cloudet.project.store import load_settings

    params = params or load_settings(root).registration
    specs = scan_face_specs(recipe)
    if specs is None:
        raise ValueError("no face of the recipe names a scan (use run_reduction for a single-scan project)")
    observations, groups = _resolve(root, specs, phase, unsaved)
    return prepare_multiscan_inputs(root, recipe, observations, phase=phase, params=params,
                                    face_sigma_mm=float(params.face_sigma_mm), provenance={"groups": groups})


def _fit_model(inputs: ReductionInputs, recipe: dict, *, include_cross, max_tilt_regions, include_photo_cross):
    faces = {alias: [r.face for r in records] for alias, records in inputs.observations.items()}
    tilts, tilt_info = {}, {}
    for alias, records in inputs.observations.items():
        for record in records:
            cov, info = face_tilt_covariance(record.points, record.face, region_mm=inputs.tilt_region_mm,
                                             face_sigma_mm=inputs.face_sigmas.get(alias, inputs.face_sigma_mm),
                                             max_regions=max_tilt_regions)
            tilts[id(record.face)], tilt_info[record.key] = cov, info
    model = MultiScanModel(inputs.pose, faces, inputs.face_sigma_mm, fixed=inputs.fixed, include_cross=include_cross,
                           tilts=tilts, sign_faces=sign_dependent_faces(recipe), deltas=inputs.face_sigmas,
                           llp=inputs.llp, photo=inputs.photo, photo_cross=inputs.photo_cross,
                           include_photo_cross=include_photo_cross)
    return model, tilt_info


def run_multiscan_reduction(root: str | Path, recipe: dict, *, phase: str = "measure", params=None,
                            include_cross: bool = True, model_out: list | None = None,
                            max_tilt_regions: int | None = DEFAULT_MAX_TILT_REGIONS, include_photo_cross: bool = True,
                            unsaved: dict | None = None):
    """Run ``recipe`` (faces naming scans) on the project's ``phase`` faces in the registered frame,
    with a 1σ per result. Returns a :class:`~cloudet.reduction.session.ReductionResult` whose
    records carry ``sigma`` and whose ``uncertainty`` says what was used. Observations may name their
    phase (``"phase": "register"``: Mark's planes); ``phase`` is for those that do not. ``unsaved``: planes not
    saved yet, used instead of their groups on disk (:func:`_resolve`; Measure's Fit before Save All)."""
    from cloudet.registration.named_faces import follow_names

    root = Path(root)
    recipe, changed = follow_names(root, recipe)
    inputs = _legacy_inputs(root, recipe, phase, params, unsaved)
    if changed:
        inputs.notes.append("faces taken as named now (members or settings differ from the recipe's): " + ", ".join(changed))
    return reduce_observations(recipe, inputs, include_cross=include_cross, model_out=model_out,
                               max_tilt_regions=max_tilt_regions, include_photo_cross=include_photo_cross)


def reduce_observations(recipe: dict, inputs: ReductionInputs, *, include_cross: bool = True,
                        model_out: list | None = None, max_tilt_regions: int | None = DEFAULT_MAX_TILT_REGIONS,
                        include_photo_cross: bool = True):
    """Compute planes, construction and uncertainties from resolved observations."""
    from cloudet.reduction.session import export_reduction_result

    model, tilt_info = _fit_model(inputs, recipe, include_cross=include_cross, max_tilt_regions=max_tilt_regions,
                                  include_photo_cross=include_photo_cross)
    resolved, faces = inputs.observations, model.faces
    warnings = list(inputs.warnings)
    if model_out is not None:
        model_out.append(model)
    records = {a: {"group_name": a, "group_id": -1, "plane_index": 0, "quality": {}} for a in faces}
    sess, unc, y0 = _propagate(recipe, model, records, inputs.perfect)
    result = export_reduction_result(sess, source_project=inputs.source_project, export=recipe.get("export"),
                                     aligned_frame=sess.rigid_frame())
    measures = {str(m["id"]): m for m in result.measures or []}
    for key, rows in unc.layout.rows.items():
        kind, eid = key
        if kind == "measure":
            m = measures[eid]
            m["sigma"] = _sigma_of(unc, key, float(m["value"]), str(m["op"]))
            continue
        sig = _sigma_of(unc, key)
        if kind == "plane":
            rec = dict(result.planes[eid])
            rec["sigma"] = {**sig, "reference_point": unc.layout.nominal[key][1].tolist()}
            if eid in faces:  # where the face comes from: these, not the record's group fields
                rec["group_id"], rec["group_name"] = None, None
                rec["observations"] = [{"scan": r.face.scan, "phase": r.phase, "group": r.face.group,
                                        "plane_index": r.face.plane_index, "n_points": r.face.n_points}
                                       for r in resolved[eid]]
                if eid in model.photo:
                    ph = model.photo[eid]
                    rec["photogrammetry"] = {"points": list(ph.names), "thickness_mm": ph.thickness_mm,
                                             "thickness_sigma_mm": ph.thickness_sigma_mm, "outward": ph.outward_source}
                rec["llp"] = (model.gls[eid]["mode"] if eid in model.gls else "full")  # as used (a fallback says full)
                rec["pick_check"] = _pick_checks(model, eid, resolved[eid], inputs.pose)
                for sid, pc in rec["pick_check"].items():
                    if pc["warn"]:
                        warnings.append(f"faces.{eid}: {sid}'s pick: {pc['why']}")
                rec["face_sigma_mm"] = float(model.deltas.get(eid, inputs.face_sigma_mm))
                if model.consistency.get(eid):
                    rec["merge"] = model.consistency[eid]
            result.planes[eid] = rec
        elif kind == "line":
            result.lines[eid] = {**result.lines[eid],
                                 "sigma": {**sig, "reference_point": unc.layout.nominal[key][0].tolist()}}
        elif kind == "point":
            result.points[eid] = {**result.points[eid], "sigma": sig}
        elif kind.startswith("aligned_") and result.aligned:
            group = {"aligned_point": "points", "aligned_plane": "planes", "aligned_line": "lines"}[kind]
            if eid in result.aligned.get(group, {}):
                if kind != "aligned_point":
                    ref = unc.layout.nominal[key][1 if kind == "aligned_plane" else 0]
                    sig = {**sig, "reference_point": np.asarray(ref).tolist()}
                result.aligned[group][eid] = {**result.aligned[group][eid], "sigma": sig}
    for alias, c in model.consistency.items():
        if alias in model.gls and not c.get("one_face", True):
            warnings.append(f"faces.{alias}: its planes disagree (χ² {c['chi2']:.1f} > {c['chi2_limit']:.1f} for "
                            f"{c['dof']} dof): not one face, or a σ too small (merged anyway; see its merge)")
    result.uncertainty = {
        **inputs.used,
        "phase": inputs.phase,
        "face_sigma_mm": inputs.face_sigma_mm,
        "face_tilts": tilt_info,
        "max_tilt_regions": max_tilt_regions,
        "photogrammetry": inputs.perfect is not None,
        "warnings": warnings,
        "notes": list(inputs.notes),
    }
    return result


def suggest_face_merges(root: str | Path, phase: str = "measure", *, phases: tuple | None = None,
                        max_angle_deg: float = 1.0, max_gap_mm: float = 2.0, require_overlap: bool = True,
                        params=None) -> list[dict]:
    """Faces of different scans that look like one face, as recipe face specs to merge (nothing is
    merged by this; a person decides). The rule of ``evaluate-faces --estimate-delta``: normals within
    ``max_angle_deg``, ``max_gap_mm`` apart along the normal and, with ``require_overlap``, each centre
    within the other's extent; without it, one plane seen in places that do not overlap (as the
    non-overlapping plane ties; then use a tighter angle and gap). ``phases``: the phases whose
    planes are compared (default: ``phase``'s only; Mark's are "register"). Each candidate: the angle,
    the difference n_A · (c_B − c_A) (µm), the centres' distance, the overlap (the smaller fraction of
    one face's extent inside the other's) and the ratio of the difference to its predicted 1σ."""
    from cloudet.project.store import load_settings
    from cloudet.registration.propagate import PlaneObservation, plane_pair_gap

    root = Path(root)
    params = params or load_settings(root).registration
    pose = load_pose_covariance(root)
    planes = []
    for ph in (phases or (phase,)):
        planes += [(p, ph) for p in load_face_planes(root, ph) if p.scan in pose.transforms]
    reg = {}
    for p, ph in planes:
        T = pose.transforms[p.scan]
        reg[id(p)] = (T[:3, :3] @ p.normal, T[:3, :3] @ p.center + T[:3, 3], p.corners @ T[:3, :3].T + T[:3, 3])

    def uv(c, k):
        e1, e2 = k[1] - k[0], k[3] - k[0]
        q = c - k[0]
        return float(q @ e1) / float(e1 @ e1), float(q @ e2) / float(e2 @ e2)

    def inside(c, k):
        u, v = uv(c, k)
        return 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0

    def fraction_in(ka, kb):
        grid = [ka[0] + s1 * (ka[1] - ka[0]) + s2 * (ka[3] - ka[0]) for s1 in np.linspace(0.05, 0.95, 7)
                for s2 in np.linspace(0.05, 0.95, 7)]
        return float(np.mean([inside(g, kb) for g in grid]))

    def label(p, ph):
        return p.label if ph == "measure" else f"{ph}:{p.label}"

    cos_min = float(np.cos(np.radians(max_angle_deg)))
    out = []
    for (pa, pha), (pb, phb) in combinations(planes, 2):
        na, ca, ka = reg[id(pa)]
        nb, cb, kb = reg[id(pb)]
        if pa.scan == pb.scan or abs(float(na @ nb)) < cos_min or abs(float(na @ (cb - ca))) > max_gap_mm:
            continue
        overlap = min(fraction_in(ka, kb), fraction_in(kb, ka))
        if require_overlap and not (inside(ca, kb) and inside(cb, ka)):
            continue
        oa = PlaneObservation(pa.scan, pa.normal, pa.center, n_points=pa.n_points, face_sigma_mm=params.face_sigma_mm,
                              sigma_point_mm=pa.sigma_point_mm)
        ob = PlaneObservation(pb.scan, pb.normal, pb.center, n_points=pb.n_points, face_sigma_mm=params.face_sigma_mm,
                              sigma_point_mm=pb.sigma_point_mm)
        g = plane_pair_gap(ob, oa, pose)  # n_A · (c_B − c_A) and its 1σ
        out.append({"faces": [label(pa, pha), label(pb, phb)], "gap_mm": g.gap_mm,
                    "angle_deg": float(np.degrees(np.arccos(min(1.0, abs(float(na @ nb)))))),
                    "centre_distance_mm": float(np.linalg.norm(cb - ca)), "overlap": overlap,
                    "sigma_mm": g.sigma_mm, "ratio": g.gap_mm / g.sigma_mm if g.sigma_mm > 0 else float("nan"),
                    "spec": {"from": "group", "kind": "plane", "scans": [
                        {"scan": p.scan, "phase": ph, "name": p.group, "plane_index": p.plane_index}
                        for p, ph in ((pa, pha), (pb, phb))]}})
    return out


def face_relation(root: str | Path, recipe: dict, a: str, b: str, *, phase: str = "measure", params=None,
                  max_tilt_regions: int | None = DEFAULT_MAX_TILT_REGIONS) -> dict:
    """The distance and angle between faces ``a`` and ``b`` of ``recipe`` with their 1σ, split as a
    reduction's are (scan connection, plane fit, photogrammetry share): the distance of B's plane from
    A's reference point (on A, along B's normal; µm) and the angle between their normals (degrees; its
    1σ from the relative tilt's two components, the larger)."""
    root = Path(root)
    from cloudet.registration.named_faces import follow_names

    recipe, _changed = follow_names(Path(root), recipe)
    inputs = _legacy_inputs(root, recipe, phase, params, None)
    model, _ = _fit_model(inputs, recipe, include_cross=True, max_tilt_regions=max_tilt_regions,
                           include_photo_cross=True)
    pA = model.ref_points[a]
    nA0, nB0 = model.normals[a], model.normals[b]
    u, v = _perp(nA0)

    def y(z):
        P = model.planes(z)
        A, B = P[a], P[b]
        na, da = (A.normal, A.d) if A.normal @ nA0 >= 0 else (-A.normal, -A.d)
        nb, db = (B.normal, B.d) if B.normal @ nB0 >= 0 else (-B.normal, -B.d)
        p = pA - (na @ pA + da) * na  # A's point nearest its reference point
        t = nb - (nb @ na) * na  # B's normal's part off A's
        return np.array([nb @ p + db, t @ u, t @ v])

    y0 = y(None)
    steps = model._steps()
    J = np.zeros((3, model.size))
    for k in range(model.size):
        dz = np.zeros(model.size)
        dz[k] = steps[k]
        J[:, k] = (y(dz) - y(-dz)) / (2 * steps[k])
    n0, n1 = model.n_pose, model.n_pose + model.n_fit
    Jx, Je, Jp = J[:, :n0], J[:, n0:n1], J[:, n1:]
    cov = {"connection": Jx @ model.pose_block() @ Jx.T, "fit": Je @ model.fit_block() @ Je.T}
    cov["total"] = cov["connection"] + cov["fit"]
    if model.n_photo:
        X = Jx @ model.cross_block() @ Jp.T
        cov["total"] = cov["total"] + Jp @ model.photo_block() @ Jp.T + X + X.T
    if inputs.perfect is not None:
        cov["photogrammetry"] = cov["connection"] - Jx @ model.pose_block(inputs.perfect) @ Jx.T
    nb = model.planes()[b].normal
    angle = float(np.degrees(np.arccos(min(1.0, abs(float(nb @ nA0))))))
    out = {"distance_um": float(y0[0]) * 1e3, "angle_deg": angle, "notes": inputs.notes, "warnings": inputs.warnings}
    for part in ("total", "connection", "fit", "photogrammetry"):
        C = cov.get(part)
        out[f"distance_sigma_{part}_um"] = None if C is None else float(np.sqrt(max(C[0, 0], 0.0))) * 1e3
        out[f"angle_sigma_{part}_deg"] = (None if C is None else
                                          float(np.degrees(np.sqrt(max(np.linalg.eigvalsh(C[1:, 1:]).max(), 0.0)))))
    return out
