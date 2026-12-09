"""Propagate pose and face errors into measurements."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import numpy as np
from cloudet.measure.recipe_checks import frame_ref_ids
from cloudet.measure.session_history import construct_operand_ids
from cloudet.core.plane import Plane
from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.measure.multiscan_model import (MultiScanModel)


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

    faces = set((recipe.get("faces") or {}).keys())
    reads = {str(st["id"]): construct_operand_ids(st) for st in recipe.get("construct") or [] if "id" in st}
    todo = set()
    for st in recipe.get("construct") or []:
        if str(st.get("op")) in SIGN_OPS:
            todo |= construct_operand_ids(st)
    if recipe.get("frame"):
        todo |= frame_ref_ids(recipe["frame"])
    seen: set[str] = set()
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        todo |= reads.get(k, set())
    return frozenset(seen & faces)


def _session_for(recipe: dict, planes: dict[str, Plane], records: dict[str, dict]):
    from cloudet.measure.reduction_session import ReductionSession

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
