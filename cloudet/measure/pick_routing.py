"""Route Measure picks to object faces and merge each scan’s selected indices."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from cloudet.core.plane_geometry import plane_uv_basis
from cloudet.data.object_faces import Face, Source
from cloudet.data.objects import Objects
from cloudet.data.records import edit_timestamp

from cloudet.data.constants import PICK_ANGLE_MRAD, SAME_PLANE_MM as OVERLAP_MM, SAME_PLANE_DEG as OVERLAP_DEG


@dataclass(frozen=True)
class FaceGeom:
    """A face in the registered frame: its plane (unit normal, a point) and in-plane extent (u, v min/max along
    two axes of the plane)."""

    face: str
    normal: np.ndarray
    point: np.ndarray
    axes: np.ndarray  # 2 × 3
    extent: tuple  # (umin, umax, vmin, vmax)


def face_geom(face: str, points: np.ndarray, normal: np.ndarray | None = None) -> FaceGeom | None:
    """A face's geometry from points on it (registered frame): its plane (``normal`` given, or fitted to three or
    more points) and their extent. None for fewer than three points without a normal."""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(P) == 0 or (normal is None and len(P) < 3):
        return None
    c = P.mean(axis=0)
    n = np.asarray(normal, dtype=np.float64) if normal is not None else np.linalg.svd(P - c, full_matrices=False)[2][2]
    n = n / np.linalg.norm(n)
    A = np.array(plane_uv_basis(n, normalized=True))
    q = (P - c) @ A.T
    return FaceGeom(face, n, c, A, (float(q[:, 0].min()), float(q[:, 0].max()), float(q[:, 1].min()), float(q[:, 1].max())))


@dataclass(frozen=True)
class PickInfo:
    """A P: its scan, its range (source-cloud vertex numbers), the photogrammetry names of the stickers inside
    the range, and its plane and points in the registered frame (for rule 3; None when unregistered)."""

    scan: str
    region: np.ndarray
    photo: tuple = ()
    normal: np.ndarray | None = None
    points: np.ndarray | None = None  # registered (a sample is enough: the extent and the centre)


@dataclass
class Routing:
    face: str | None  # the face it goes to; None: a new Unassigned face (rule 4) or refused
    rule: int | str  # 1, 2, 3, 4, or "refused" (stickers on two faces)
    why: str
    notices: list = field(default_factory=list)


def overlaps(g: FaceGeom, normal: np.ndarray, P: np.ndarray, *, tol_mm: float = OVERLAP_MM,
             tol_deg: float = OVERLAP_DEG) -> tuple[bool, float, float]:
    """Whether a pick (its plane's normal, its registered points) overlaps face ``g``: within ``tol_deg`` of its
    plane, its centre within ``tol_mm`` of it, and its extent on the plane meeting the face's. Returns (overlaps,
    distance mm, angle °)."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    ang = float(np.degrees(np.arccos(min(1.0, abs(float(n @ g.normal))))))
    c = P.mean(axis=0)
    dist = float(abs((c - g.point) @ g.normal))
    q = (P - g.point) @ g.axes.T
    u0, u1, v0, v1 = g.extent
    meets = q[:, 0].max() >= u0 - tol_mm and q[:, 0].min() <= u1 + tol_mm and \
        q[:, 1].max() >= v0 - tol_mm and q[:, 1].min() <= v1 + tol_mm
    return (ang <= tol_deg and dist <= tol_mm and bool(meets)), dist, ang


def _ordered_overlaps(pick, geometries, tolerance_mm, tolerance_deg):
    if pick.normal is None or pick.points is None or not len(pick.points):
        return []
    points = np.asarray(pick.points, dtype=np.float64).reshape(-1, 3)
    rows = geometries.items() if isinstance(geometries, Mapping) else geometries
    candidates = []
    for face, geometry in rows:
        matches, distance, angle = overlaps(geometry, pick.normal, points, tol_mm=tolerance_mm, tol_deg=tolerance_deg)
        if matches:
            candidates.append((distance, angle, face))
    return sorted(candidates)


def route_pick(objs: Objects, pick: PickInfo, geoms: Mapping[str, FaceGeom] | Iterable[tuple[str, FaceGeom]], *,
               add_to: str | None = None,
               tol_mm: float = OVERLAP_MM, tol_deg: float | None = None, values=None, shared_faces: Mapping[str, tuple[str, ...]] | None = None) -> Routing:
    """Choose an explicit face, matched stickers, shared source rows or matching geometry, in that order."""
    if values is not None:
        tol_mm = values.pick_same_face_mm
    if tol_deg is None:
        angle_mrad = PICK_ANGLE_MRAD if values is None else values.pick_angle_mrad
        tol_deg = float(np.degrees(angle_mrad * 1e-3))
    by_face = {}
    for n in pick.photo:
        f = objs.face_of_photo(n)
        if f is not None:
            by_face.setdefault(f.id, []).append(n)
    two = len(by_face) > 1
    stickers = ", ".join(f"{fid} ({', '.join(ns)})" for fid, ns in sorted(by_face.items()))

    if add_to is not None:
        objs.face(add_to)  # it exists
        r = Routing(add_to, 1, f"the selected face {add_to}")
        if two:
            r.notices.append(f"the stickers in the range point to two faces: {stickers}")
        elif by_face and next(iter(by_face)) != add_to:
            r.notices.append(f"the stickers in the range point to {stickers}, not {add_to}")
        elif not by_face:
            over = _ordered_overlaps(pick, geoms, tol_mm, tol_deg)
            if over and over[0][2] != add_to:
                distance, angle, face = over[0]
                r.notices.append(f"it overlaps {face} ({distance:.1f} mm, {np.radians(angle) * 1000:.2f} mrad), not {add_to}")
        return r
    if two:
        return Routing(None, "refused", f"the stickers in the range point to two faces: {stickers}; not added")
    if shared_faces and len(shared_faces) > 1:
        names = ", ".join(sorted(f"{_face_label(objs, identity)} ({', '.join(scans)})"
                                 for identity, scans in shared_faces.items()))
        return Routing(None, "refused", f"These scan points already belong to {names}. "
                       "Choose the destination face in Next Pick.")
    if not by_face and shared_faces:
        identity, = shared_faces
        return Routing(identity, 3, f"it shares the same source points as {identity}")
    over = _ordered_overlaps(pick, geoms, tol_mm, tol_deg)
    if by_face:
        fid, ns = next(iter(by_face.items()))
        r = Routing(fid, 2, f"{len(ns)} sticker(s) in the range are on {fid} ({', '.join(ns)})")
        if over and over[0][2] != fid:
            r.notices.append(f"it also overlaps {over[0][2]} ({over[0][0]:.1f} mm, {np.radians(over[0][1]) * 1000:.2f} mrad)")
        return r
    if over:
        d, a, fid = over[0]
        r = Routing(fid, 3, f"it overlaps {fid} in the registered frame ({d:.1f} mm, {np.radians(a) * 1000:.2f} mrad)")
        if len(over) > 1:
            r.notices.append("it overlaps " + ", ".join(f"{x[2]} ({x[0]:.1f} mm)" for x in over[1:]) + " too")
        return r
    return Routing(None, 4, "no sticker in the range and no face it overlaps: a new face (Unassigned)")



def _face_label(objects, identity):
    face = objects.face(identity)
    owner = objects.owner(identity)
    return face.name if owner is None else f"{owner.name} › {face.name}"


def add_pick(objs: Objects, routing: Routing, pick: PickInfo, *, name: str | None = None,
             at: str | None = None) -> tuple[Face | None, int]:
    """``pick`` added where ``routing`` says (rule 4: a new Unassigned face "face N", or ``name``). One pick per face
    and scan: joined to the one there (its region the union; saved groups it refers to kept with it, read as one
    union). Returns the face and how many vertex numbers are new to its region (0: the same points again; when
    it also refers to saved groups, some of them may be among their inliers — still counted once when read).
    Refused: (None, 0)."""
    if routing.rule == "refused":
        return None, 0
    region = np.unique(np.asarray(pick.region, dtype=np.int64))
    if routing.face is None:
        k = 1
        names = {f.name for _o, f in objs.faces()}
        while f"face {k}" in names:
            k += 1
        face = objs.add_face(Face(objs.allocate_face_id(), name or f"face {k}", None, (), [],
                                  {"by": "pick", "rule": 4, "at": at or edit_timestamp()}))
    else:
        face = objs.face(routing.face)
    old = next((s for s in face.sources if s.kind == "pick" and s.scan == pick.scan), None)
    if old is None:
        face.sources.append(Source("pick", pick.scan, region=region))
        return face, int(len(region))
    before = np.zeros(0, dtype=np.int64) if old.region is None else old.region
    joined = np.union1d(before, region)
    face.sources[face.sources.index(old)] = Source("pick", pick.scan, region=joined, refs=old.refs)
    return face, int(len(joined) - len(before))
