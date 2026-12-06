"""Which face a source belongs to.

- :func:`assign_mark_faces` reads the saved choice of object face for each Mark plane.
  :func:`assign_mark_faces_from_stickers` supplies the legacy browser's sticker-based suggestions.
- :func:`route_pick` — where a Measure P goes (layout design M1): 1 the face selected (Add mode); 2 the one face the
  stickers inside its range point to; 3 an existing face it overlaps in the registered frame (3 mm, 2 mrad); 4 a new
  face (Unassigned). When 2–4 disagree with the person's choice they are said, not followed; stickers pointing to
  two faces: not added, said.
- :func:`add_pick` — a pick joined to its face: one source per face and scan, the union of the vertex numbers
  (the same point never counted twice).
Pure functions over plain inputs (the CLI and the tests make them; the GUI will).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cloudet.objects.model import Face, Objects, Source, now

__all__ = ["FaceGeom", "MarkFace", "MarkAssignment", "PickInfo", "Routing", "add_pick", "assign_mark_faces",
           "face_geom", "route_pick", "OVERLAP_MM", "OVERLAP_DEG"]

from cloudet.project.rules import PICK_ANGLE_MRAD, SAME_PLANE_MM as OVERLAP_MM, SAME_PLANE_DEG as OVERLAP_DEG


# ---------------------------------------------------------------------- Mark faces


@dataclass(frozen=True)
class MarkFace:
    """A Register group's plane and what is known of its stickers: ``circles`` found on it, ``markers`` the
    sticker names those circles carry in markers.json, ``photo`` the photogrammetry names matched to them."""

    scan: str
    group_id: int
    plane_index: int = 0
    group: str = ""
    circles: int = 0
    markers: tuple = ()
    photo: tuple = ()

    @property
    def key(self):
        return self.scan, self.group_id, self.plane_index


@dataclass
class MarkAssignment:
    given: dict = field(default_factory=dict)  # (scan, group_id, plane_index) -> face id
    not_given: list = field(default_factory=list)  # (MarkFace, reason)
    warnings: list = field(default_factory=list)  # Mark faces pointing to two or more faces


def assign_mark_faces(objs: Objects, marks: list[MarkFace]) -> MarkAssignment:
    """Use saved Mark assignments for the planes currently in the project."""
    named = {s.mark_key: f.id for _o, f in objs.faces() for s in f.sources if s.kind == "mark"}
    return MarkAssignment(given={m.key: named[m.key] for m in marks if m.key in named},
                          not_given=[(m, "no face selected") for m in marks if m.key not in named])


def assign_mark_faces_from_stickers(objs: Objects, marks: list[MarkFace]) -> MarkAssignment:
    """Each Mark face to the one face its stickers' photogrammetry names are on. A Register plane is in one face
    only: one already kept in a face (named in faces.json) is not given again — to that face it is there once,
    to another one it is not given and said."""
    named = {s.mark_key: f.id for _o, f in objs.faces() for s in f.sources if s.kind == "mark"}
    out = MarkAssignment()
    for m in marks:
        key = (m.scan, m.group_id, m.plane_index)
        if not m.circles:
            out.not_given.append((m, "no stickers found on it"))
            continue
        if not m.markers:
            out.not_given.append((m, f"{m.circles} circle(s), none exported to markers.json"))
            continue
        if not m.photo:
            out.not_given.append((m, f"stickers {', '.join(m.markers)} matched to no photogrammetry point"))
            continue
        faces = {}
        for n in m.photo:
            f = objs.face_of_photo(n)
            faces.setdefault(None if f is None else f.id, []).append(n)
        known = {fid: ns for fid, ns in faces.items() if fid is not None}
        if not known:
            out.not_given.append((m, f"its photogrammetry points {', '.join(m.photo)} are on no face"))
        elif len(known) > 1:
            why = "points to " + " and ".join(f"{fid} ({', '.join(ns)})" for fid, ns in sorted(known.items()))
            out.not_given.append((m, why + ": not used (pick it again in Measure)"))
            out.warnings.append(f"{m.scan} {m.group or m.group_id} p{m.plane_index}: {why}")
        elif key in named:
            fid = next(iter(known))
            if named[key] == fid:
                out.not_given.append((m, f"kept in {fid} already (named in faces.json); not given twice"))
            else:
                why = f"named {named[key]} in faces.json, its stickers point to {fid}"
                out.not_given.append((m, why + ": not given (a Register plane is in one face)"))
                out.warnings.append(f"{m.scan} {m.group or m.group_id} p{m.plane_index}: {why}")
        else:
            out.given[key] = next(iter(known))
    return out


def mark_sources(objs: Objects, marks: list[MarkFace], a: MarkAssignment) -> dict:
    """face id -> its Mark sources (as the face's LLP of each scan)."""
    by_key = {m.key: m for m in marks}
    saved = {s.mark_key: s for _, f in objs.faces() for s in f.sources if s.kind == "mark"}
    out = {}
    for key, fid in sorted(a.given.items()):
        m = by_key[key]
        out.setdefault(fid, []).append(saved.get(key) or Source("mark", m.scan, m.group_id, m.plane_index,
                                                                group=m.group or None))
    return out


# ---------------------------------------------------------------------- Measure's P


@dataclass(frozen=True)
class FaceGeom:
    """A face in the registered frame: its plane (unit normal, a point) and in-plane extent (u, v min/max along
    two axes of the plane)."""

    face: str
    normal: np.ndarray
    point: np.ndarray
    axes: np.ndarray  # 2 × 3
    extent: tuple  # (umin, umax, vmin, vmax)


def _axes(n: np.ndarray) -> np.ndarray:
    u = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    return np.array([u, np.cross(n, u)])


def face_geom(face: str, points: np.ndarray, normal: np.ndarray | None = None) -> FaceGeom | None:
    """A face's geometry from points on it (registered frame): its plane (``normal`` given, or fitted to three or
    more points) and their extent. None for fewer than three points without a normal."""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(P) == 0 or (normal is None and len(P) < 3):
        return None
    c = P.mean(axis=0)
    n = np.asarray(normal, dtype=np.float64) if normal is not None else np.linalg.svd(P - c)[2][2]
    n = n / np.linalg.norm(n)
    A = _axes(n)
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


def route_pick(objs: Objects, pick: PickInfo, geoms: dict, *, add_to: str | None = None,
               tol_mm: float = OVERLAP_MM, tol_deg: float | None = None, values=None) -> Routing:
    """Where ``pick`` goes (rules 1–4, see the module docstring). ``geoms``: face id -> FaceGeom (registered)."""
    if values is not None:
        tol_mm = values.same_plane_mm
    if tol_deg is None:
        angle_mrad = PICK_ANGLE_MRAD if values is None else values.pick_angle_mrad
        tol_deg = float(np.degrees(angle_mrad * 1e-3))
    by_face = {}
    for n in pick.photo:
        f = objs.face_of_photo(n)
        if f is not None:
            by_face.setdefault(f.id, []).append(n)
    over = []
    if pick.normal is not None and pick.points is not None and len(pick.points):
        P = np.asarray(pick.points, dtype=np.float64).reshape(-1, 3)
        for fid, g in geoms.items():
            ok, d, a = overlaps(g, pick.normal, P, tol_mm=tol_mm, tol_deg=tol_deg)
            if ok:
                over.append((d, a, fid))
        over.sort()
    two = len(by_face) > 1
    stickers = ", ".join(f"{fid} ({', '.join(ns)})" for fid, ns in sorted(by_face.items()))

    if add_to is not None:
        objs.face(add_to)  # it exists
        r = Routing(add_to, 1, f"the selected face {add_to}")
        if two:
            r.notices.append(f"the stickers in the range point to two faces: {stickers}")
        elif by_face and next(iter(by_face)) != add_to:
            r.notices.append(f"the stickers in the range point to {stickers}, not {add_to}")
        elif not by_face and over and over[0][2] != add_to:
            r.notices.append(f"it overlaps {over[0][2]} ({over[0][0]:.1f} mm, {np.radians(over[0][1]) * 1000:.2f} mrad), not {add_to}")
        return r
    if two:
        return Routing(None, "refused", f"the stickers in the range point to two faces: {stickers}; not added")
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
        face = objs.add_face(Face(f"u{k}", name or f"face {k}", None, (), [],
                                  {"by": "pick", "rule": 4, "at": at or now()}))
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
