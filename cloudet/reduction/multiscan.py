"""Reduction across the scans of a multi-scan project, with 1σ (design notes).

A recipe face that names a scan (``"scan": id``) or several (``"scans": [...]``,
one physical face seen by each) is read from that scan's groups of a phase
(Measure by default) in the scan's frame, moved into the registered frame by
``transforms.json``, and the faces seen by several scans are merged (GLS with
the registration's pose covariance, cross-blocks included). The rest of the
recipe (construct, frame, measures) runs unchanged on those planes.

Every result gets a 1σ by linear propagation of

* the scan poses' posterior covariance (``covariance.npz``, its blocks between
  scans included): the **scan connection**;
* each observed face's offset error along its normal, δ² + σ_point²/N (δ is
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
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

from cloudet.core.plane import Plane
from cloudet.registration.faces import FacePlane, load_face_planes
from cloudet.registration.propagate import (
    PlaneObservation,
    PoseCovariance,
    _observation_offset_covariance,
    load_pose_covariance,
    register_plane,
)

__all__ = [
    "MultiScanModel",
    "Uncertainty",
    "reduction_registration_stale",
    "registration_record",
    "run_multiscan_reduction",
    "scan_face_specs",
    "suggest_face_merges",
]

PARTS = ("total", "connection", "fit")


# --------------------------------------------------------------------------- recipe


def scan_face_specs(recipe: dict) -> dict[str, list[dict]] | None:
    """The faces of ``recipe`` that name scans, as ``{alias: [observation spec, ...]}``; None when
    no face names a scan (a single-scan recipe: unchanged path). Mixing faces with and without a
    scan, or naming a scan for a cylinder or circle, is an error."""
    faces = recipe.get("faces") or {}
    named = {a: s for a, s in faces.items() if isinstance(s, dict) and ("scan" in s or "scans" in s)}
    if not named:
        return None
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
        if not obs:
            raise ValueError(f"faces.{alias}: scans is empty")
        parsed = []
        for k, o in enumerate(obs):
            if not isinstance(o, dict) or not o.get("scan"):
                raise ValueError(f"faces.{alias}: observation {k} needs a scan")
            if o.get("name") is None:
                raise ValueError(f"faces.{alias}: observation {k} needs the group's name")
            parsed.append({"scan": str(o["scan"]), "name": str(o["name"]), "plane_index": int(o.get("plane_index", 0))})
        seen = [(p["scan"], p["name"], p["plane_index"]) for p in parsed]
        if len(set(seen)) != len(seen):
            raise ValueError(f"faces.{alias}: an observation is listed twice")
        out[str(alias)] = parsed
    return out


def _resolve(root: Path, specs: dict[str, list[dict]], phase: str) -> dict[str, list[FacePlane]]:
    planes = load_face_planes(root, phase)
    by_key = {(p.scan, p.group, p.plane_index): p for p in planes}
    out: dict[str, list[FacePlane]] = {}
    for alias, obs in specs.items():
        got = []
        for o in obs:
            p = by_key.get((o["scan"], o["name"], o["plane_index"]))
            if p is None:
                raise KeyError(f"faces.{alias}: no fitted plane {o['plane_index']} of group {o['name']!r} "
                               f"in {o['scan']} ({phase})")
            got.append(p)
        out[alias] = got
    return out


# --------------------------------------------------------------------------- model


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
    fit_var: float


@dataclass
class MultiScanModel:
    """The faces of a recipe as functions of the random variables
    ``z = [twist of every registered scan (6 each) | offset error of every observation]``."""

    pose: PoseCovariance
    faces: dict[str, list[FacePlane]]
    delta_mm: float
    include_cross: bool = True
    obs: list[_Obs] = field(init=False)
    scans: list[str] = field(init=False)
    weights: dict[str, np.ndarray] = field(init=False)  # fixed GLS weights per face
    normals: dict[str, np.ndarray] = field(init=False)  # nominal merged normals
    ref_points: dict[str, np.ndarray] = field(init=False)  # GLS-weighted centroids on the merged planes

    def __post_init__(self) -> None:
        self.obs = []
        for alias, planes in self.faces.items():
            for p in planes:
                if p.scan not in self.pose.transforms:
                    raise KeyError(f"faces.{alias}: {p.scan} has no registration (transforms.json)")
                r = register_plane(self._observation(p), self.pose)
                self.obs.append(_Obs(alias, p, p.scan, r.normal, r.center, r.fit_var_mm2))
        self.scans = sorted({o.scan for o in self.obs if o.scan in self.pose.scan_columns})
        self.weights, self.normals, self.ref_points = {}, {}, {}
        for alias in self.faces:
            mine = [o for o in self.obs if o.alias == alias]
            n = np.zeros(3)
            for o in mine:
                n += o.n_world if o.n_world @ mine[0].n_world >= 0 else -o.n_world
            n /= np.linalg.norm(n)
            regs = [register_plane(self._observation(o.face), self.pose) for o in mine]
            C = _observation_offset_covariance(regs, self.pose, n, include_cross=self.include_cross)
            W = np.linalg.pinv(C)
            one = np.ones(len(mine))
            w = W @ one / float(one @ W @ one)
            self.weights[alias] = w
            self.normals[alias] = n
            c = sum(wi * o.c_world for wi, o in zip(w, mine))
            off = float(sum(wi * float(n @ o.c_world) for wi, o in zip(w, mine)))
            self.ref_points[alias] = c + (off - float(n @ c)) * n

    def _observation(self, p: FacePlane) -> PlaneObservation:
        return PlaneObservation(p.scan, p.normal, p.center, n_points=p.n_points, delta_mm=self.delta_mm,
                                sigma_point_mm=p.sigma_point_mm)

    @property
    def n_pose(self) -> int:
        return 6 * len(self.scans)

    @property
    def size(self) -> int:
        return self.n_pose + len(self.obs)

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
        return np.diag([o.fit_var for o in self.obs])

    def planes(self, z: np.ndarray | None = None) -> dict[str, Plane]:
        """Every face as a registered-frame plane for the variables ``z`` (None: nominal)."""
        z = np.zeros(self.size) if z is None else np.asarray(z, dtype=np.float64)
        o0 = self.pose.origin
        col = {s: 6 * i for i, s in enumerate(self.scans)}
        out = {}
        for alias in self.faces:
            ns, offs = [], []
            for k, o in enumerate(self.obs):
                if o.alias != alias:
                    continue
                n, c = o.n_world, o.c_world
                if o.scan in col:
                    xi = z[col[o.scan]:col[o.scan] + 6]
                    R = _rotation(xi[:3])
                    n = R @ n
                    c = R @ (c - o0) + o0 + xi[3:]
                c = c + z[self.n_pose + k] * n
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
        elif kind == "line":
            ln = session.line(eid)
            d = np.asarray(ln.direction, float)
            lay.add(("line", eid), 4, (np.asarray(ln.point, float), d / np.linalg.norm(d), *_perp(d / np.linalg.norm(d))))
        elif kind == "point":
            lay.add(("point", eid), 3, (np.asarray(session.point(eid), float),))
    for m in session.measures:
        lay.add(("measure", str(m["id"])), 1, ())
    return lay


def _outputs(session, lay: _Layout) -> np.ndarray:
    y = np.zeros(lay.size)
    measures = {str(m["id"]): m for m in session.measures}
    for (kind, eid), rows in lay.rows.items():
        nom = lay.nominal[(kind, eid)]
        if kind == "plane":
            n0, p, t1, t2 = nom
            pl = session.plane(eid)
            n, d = pl.normal, pl.d
            if n @ n0 < 0:
                n, d = -n, -d
            y[rows] = [float(n @ p + d), float(n @ t1), float(n @ t2)]
        elif kind == "line":
            p0, d0, u1, u2 = nom
            ln = session.line(eid)
            d = np.asarray(ln.direction, float)
            d = d / np.linalg.norm(d)
            if d @ d0 < 0:
                d = -d
            q = np.asarray(ln.point, float)
            q = q + float((p0 - q) @ d) * d  # the perturbed line's point nearest the nominal one
            y[rows] = [float((q - p0) @ u1), float((q - p0) @ u2), float(d @ u1), float(d @ u2)]
        elif kind == "point":
            y[rows] = session.point(eid)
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

    def block(self, part: str, key) -> np.ndarray:
        r = self.layout.rows[key]
        return self.cov[part][r, r]


def _session_for(recipe: dict, planes: dict[str, Plane], records: dict[str, dict]):
    from cloudet.reduction.session import ReductionSession

    sess = ReductionSession()
    sess.apply_recipe(copy.deepcopy(recipe), bind_face=lambda alias, _spec: (planes[alias], records[alias], None))
    return sess


def _propagate(recipe, model: MultiScanModel, records, perfect: PoseCovariance | None) -> tuple:
    nominal = _session_for(recipe, model.planes(), records)
    lay = _layout(nominal, model.ref_points)
    y0 = _outputs(nominal, lay)
    steps = np.r_[np.tile([1e-7, 1e-7, 1e-7, 1e-4, 1e-4, 1e-4], len(model.scans)), np.full(len(model.obs), 1e-4)]
    J = np.zeros((lay.size, model.size))
    for k in range(model.size):
        dz = np.zeros(model.size)
        dz[k] = steps[k]
        yp = _outputs(_session_for(recipe, model.planes(dz), records), lay)
        ym = _outputs(_session_for(recipe, model.planes(-dz), records), lay)
        J[:, k] = (yp - ym) / (2.0 * steps[k])
    Jx, Je = J[:, :model.n_pose], J[:, model.n_pose:]
    conn = Jx @ model.pose_block() @ Jx.T
    fit = Je @ model.fit_block() @ Je.T
    cov = {"connection": conn, "fit": fit, "total": conn + fit}
    if perfect is not None:
        cov["photogrammetry"] = conn - Jx @ model.pose_block(perfect) @ Jx.T
    units = {("measure", str(m["id"])): nominal.evaluate_measure(m)["unit"] for m in nominal.measures}
    return nominal, Uncertainty(lay, cov, units), y0


def _sigma_of(unc: Uncertainty, key) -> dict:
    """The 1σ of an entity or measure, per part (``None`` for a part not computed): plane → offset
    at its reference point (+ tilt); line → largest perpendicular 1σ at its point (+ tilt); point →
    largest 1σ (+ per axis); measure → its value. The photogrammetry part is a share of the
    connection (a difference of variances, clipped at 0)."""
    kind = key[0]
    head = {"plane": 1, "line": 2, "point": 3, "measure": 1}[kind]

    def largest(B):
        return float(np.sqrt(max(np.linalg.eigvalsh(B[:head, :head]).max(), 0.0)))

    out: dict = {}
    unit = unc.units.get(key, "mm")
    for part in ("total", "connection", "fit", "photogrammetry"):
        out[f"{part}_{unit}"] = largest(unc.block(part, key)) if part in unc.cov else None
    B = unc.block("total", key)
    if kind in ("plane", "line"):
        out["tilt_urad"] = float(np.sqrt(max(np.linalg.eigvalsh(B[head:, head:]).max(), 0.0))) * 1e6
    if kind == "point":
        out["axes_mm"] = [float(np.sqrt(max(v, 0.0))) for v in np.diag(B)]
    return out


# --------------------------------------------------------------------------- registration record


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def registration_record(root: str | Path) -> dict:
    """What registration a reduction used: transforms.json's date and both files' hashes."""
    import json

    reg = Path(root) / "registration"
    try:
        created = json.loads((reg / "transforms.json").read_text(encoding="utf-8")).get("created")
    except (OSError, ValueError):
        created = None
    return {"created": created, "transforms_sha256": _sha256(reg / "transforms.json"),
            "covariance_sha256": _sha256(reg / "covariance.npz")}


def reduction_registration_stale(geometry: dict, root: str | Path) -> str | None:
    """Why a geometry.json made across scans no longer matches the project's registration, or None.
    A geometry.json without a registration record (single scan) is never stale."""
    used = ((geometry.get("uncertainty") or {}).get("registration")) if isinstance(geometry, dict) else None
    if not used:
        return None
    now = registration_record(root)
    if now["transforms_sha256"] is None:
        return "the project has no registration any more (transforms.json missing)"
    if (used.get("transforms_sha256"), used.get("covariance_sha256")) != (now["transforms_sha256"], now["covariance_sha256"]):
        return (f"the registration changed since (used {used.get('created')}, now {now['created']}); "
                "run cloudet reduce again")
    return None


# --------------------------------------------------------------------------- entry points


def run_multiscan_reduction(root: str | Path, recipe: dict, *, phase: str = "measure", params=None,
                            include_cross: bool = True, model_out: list | None = None):
    """Run ``recipe`` (faces naming scans) on the project's ``phase`` faces in the registered frame,
    with a 1σ per result. Returns a :class:`~cloudet.reduction.session.ReductionResult` whose
    records carry ``sigma`` and whose ``uncertainty`` says what was used."""
    from cloudet.project.store import load_settings
    from cloudet.reduction.session import _check_recipe, export_reduction_result
    from cloudet.registration.faces import _perfect_photogrammetry_pose

    root = Path(root)
    recipe = copy.deepcopy(recipe)
    _check_recipe(recipe)
    specs = scan_face_specs(recipe)
    if specs is None:
        raise ValueError("no face of the recipe names a scan (use run_reduction for a single-scan project)")
    params = params or load_settings(root).registration
    delta = float(params.long_sigma_mm)
    faces = _resolve(root, specs, phase)
    pose = load_pose_covariance(root)
    model = MultiScanModel(pose, faces, delta, include_cross=include_cross)
    if model_out is not None:
        model_out.append(model)
    records = {}
    for alias, planes in faces.items():
        records[alias] = {"group_name": "+".join(f"{p.scan}/{p.group}" for p in planes), "group_id": -1,
                          "plane_index": planes[0].plane_index, "quality": {}}
    perfect = None
    import json

    try:
        reg = json.loads((root / "registration" / "transforms.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        reg = {}
    if params.use_photogrammetry and (reg.get("photogrammetry") or {}).get("points"):
        perfect = _perfect_photogrammetry_pose(root, params)
    sess, unc, _y0 = _propagate(recipe, model, records, perfect)
    result = export_reduction_result(sess, source_project=str(root.resolve()), export=recipe.get("export"),
                                     aligned_frame=sess.rigid_frame())
    for key in unc.layout.rows:
        kind, eid = key
        sig = _sigma_of(unc, key)
        if kind == "plane":
            rec = dict(result.planes[eid])
            rec["sigma"] = {**sig, "reference_point": unc.layout.nominal[key][1].tolist()}
            if eid in faces:
                rec["observations"] = [{"scan": p.scan, "group": p.group, "plane_index": p.plane_index,
                                        "n_points": p.n_points} for p in faces[eid]]
            result.planes[eid] = rec
        elif kind == "line":
            result.lines[eid] = {**result.lines[eid], "sigma": sig}
        elif kind == "point":
            result.points[eid] = {**result.points[eid], "sigma": sig}
        else:
            for m in result.measures or []:
                if str(m["id"]) == eid:
                    m["sigma"] = sig
    result.uncertainty = {
        "registration": registration_record(root),
        "phase": phase,
        "delta_mm": delta,
        "photogrammetry": perfect is not None,
        "notes": ["1σ by linear propagation of the scan poses' covariance (with the blocks between scans) "
                  "and each face's offset error δ² + σ_point²/N along its normal",
                  "the faces' normal-direction fit errors are not modelled"],
    }
    return result


def suggest_face_merges(root: str | Path, phase: str = "measure", *, max_angle_deg: float = 1.0,
                        max_gap_mm: float = 2.0) -> list[dict]:
    """Faces of different scans that look like one face (the rule of ``evaluate-faces
    --estimate-delta``: normals within ``max_angle_deg``, ``max_gap_mm`` apart along the normal, each
    centre within the other's extent), as recipe face specs to merge. Nothing is merged by this."""
    root = Path(root)
    pose = load_pose_covariance(root)
    planes = [p for p in load_face_planes(root, phase) if p.scan in pose.transforms]
    reg = {}
    for p in planes:
        T = pose.transforms[p.scan]
        reg[p.label] = (T[:3, :3] @ p.normal, T[:3, :3] @ p.center + T[:3, 3], p.corners @ T[:3, :3].T + T[:3, 3])

    def inside(c, k):
        e1, e2 = k[1] - k[0], k[3] - k[0]
        q = c - k[0]
        u, v = float(q @ e1) / float(e1 @ e1), float(q @ e2) / float(e2 @ e2)
        return 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0

    cos_min = float(np.cos(np.radians(max_angle_deg)))
    out = []
    for pa, pb in combinations(planes, 2):
        na, ca, ka = reg[pa.label]
        nb, cb, kb = reg[pb.label]
        if pa.scan == pb.scan or abs(float(na @ nb)) < cos_min or abs(float(nb @ (ca - cb))) > max_gap_mm:
            continue
        if inside(ca, kb) and inside(cb, ka):
            out.append({"faces": [pa.label, pb.label], "gap_mm": float(nb @ (ca - cb)),
                        "spec": {"from": "group", "kind": "plane", "scans": [
                            {"scan": p.scan, "name": p.group, "plane_index": p.plane_index} for p in (pa, pb)]}})
    return out
