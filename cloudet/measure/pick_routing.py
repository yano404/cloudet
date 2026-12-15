"""Route Measure picks to object faces and merge each scan’s selected indices."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from cloudet.core.plane_geometry import plane_uv_basis
from cloudet.data.object_faces import Face, Source
from cloudet.data.objects import Objects, catalogue_face_title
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
    coordinates = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(coordinates) == 0 or (normal is None and len(coordinates) < 3):
        return None
    centre = coordinates.mean(axis=0)
    normal = (np.asarray(normal, dtype=np.float64) if normal is not None
              else np.linalg.svd(coordinates - centre, full_matrices=False)[2][2])
    unit_normal = normal / np.linalg.norm(normal)
    plane_axes = np.array(plane_uv_basis(unit_normal, normalized=True))
    projected = (coordinates - centre) @ plane_axes.T
    extent = (float(projected[:, 0].min()), float(projected[:, 0].max()),
              float(projected[:, 1].min()), float(projected[:, 1].max()))
    return FaceGeom(face, unit_normal, centre, plane_axes, extent)


@dataclass(frozen=True)
class PickInfo:
    """A scan selection with source vertex numbers, stickers and registered geometry."""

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
    normal = np.asarray(normal, dtype=np.float64)
    unit_normal = normal / np.linalg.norm(normal)
    angle = float(np.degrees(np.arccos(min(1.0, abs(float(unit_normal @ g.normal))))))
    centre = P.mean(axis=0)
    distance = float(abs((centre - g.point) @ g.normal))
    projected = (P - g.point) @ g.axes.T
    u0, u1, v0, v1 = g.extent
    meets = (
        projected[:, 0].max() >= u0 - tol_mm and projected[:, 0].min() <= u1 + tol_mm
        and projected[:, 1].max() >= v0 - tol_mm and projected[:, 1].min() <= v1 + tol_mm
    )
    return (angle <= tol_deg and distance <= tol_mm and bool(meets)), distance, angle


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
    for point_name in pick.photo:
        face = objs.face_of_photo(point_name)
        if face is not None:
            by_face.setdefault(face.id, []).append(point_name)
    several_faces = len(by_face) > 1
    stickers = ", ".join(f"{face_id} ({', '.join(names)})" for face_id, names in sorted(by_face.items()))

    if add_to is not None:
        objs.face(add_to)  # it exists
        routing = Routing(add_to, 1, f"the selected face {add_to}")
        if several_faces:
            routing.notices.append(f"the stickers in the range point to two faces: {stickers}")
        elif by_face and next(iter(by_face)) != add_to:
            routing.notices.append(f"the stickers in the range point to {stickers}, not {add_to}")
        elif not by_face:
            candidates = _ordered_overlaps(pick, geoms, tol_mm, tol_deg)
            if candidates and candidates[0][2] != add_to:
                distance, angle, face_id = candidates[0]
                routing.notices.append(
                    f"it overlaps {face_id} ({distance:.1f} mm, {np.radians(angle) * 1000:.2f} mrad), not {add_to}"
                )
        return routing
    if several_faces:
        return Routing(None, "refused", f"the stickers in the range point to two faces: {stickers}; not added")
    if shared_faces and len(shared_faces) > 1:
        names = ", ".join(sorted(f"{catalogue_face_title(objs, identity)} ({', '.join(scans)})"
                                 for identity, scans in shared_faces.items()))
        return Routing(None, "refused", f"These scan points already belong to {names}. "
                       "Choose the destination face in Next Pick.")
    if not by_face and shared_faces:
        identity, = shared_faces
        return Routing(identity, 3, f"it shares the same source points as {identity}")
    candidates = _ordered_overlaps(pick, geoms, tol_mm, tol_deg)
    if by_face:
        face_id, names = next(iter(by_face.items()))
        routing = Routing(face_id, 2, f"{len(names)} sticker(s) in the range are on {face_id} ({', '.join(names)})")
        if candidates and candidates[0][2] != face_id:
            distance, angle, overlap_id = candidates[0]
            routing.notices.append(
                f"it also overlaps {overlap_id} ({distance:.1f} mm, {np.radians(angle) * 1000:.2f} mrad)"
            )
        return routing
    if candidates:
        distance, angle, face_id = candidates[0]
        routing = Routing(
            face_id, 3,
            f"it overlaps {face_id} in the registered frame ({distance:.1f} mm, {np.radians(angle) * 1000:.2f} mrad)",
        )
        if len(candidates) > 1:
            names = ", ".join(f"{identity} ({gap:.1f} mm)" for gap, _angle, identity in candidates[1:])
            routing.notices.append("it overlaps " + names + " too")
        return routing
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
        face_number = 1
        names = {face.name for _object, face in objs.faces()}
        while f"face {face_number}" in names:
            face_number += 1
        face = objs.add_face(Face(objs.allocate_face_id(), name or f"face {face_number}", None, (), [],
                                  {"by": "pick", "rule": 4, "at": at or edit_timestamp()}))
    else:
        face = objs.face(routing.face)
    previous_source = next((source for source in face.sources if source.kind == "pick" and source.scan == pick.scan), None)
    if previous_source is None:
        face.sources.append(Source("pick", pick.scan, region=region))
        return face, int(len(region))
    previous_region = np.zeros(0, dtype=np.int64) if previous_source.region is None else previous_source.region
    combined_region = np.union1d(previous_region, region)
    face.sources[face.sources.index(previous_source)] = Source(
        "pick", pick.scan, region=combined_region, refs=previous_source.refs,
    )
    return face, int(len(combined_region) - len(previous_region))
