"""R3 (12-02): may this ICP overlap be used? First, where the ICP looks: its points (found again from its result)
coloured by the face they lie on, drawn over the two scans; then, for a face chosen, the old window's Review of
that face (:func:`cloudet.registration.face_gap.face_gap_project`: the heights from the scans' common plane, a section
with each scan's points and moving median, each scan's d and 1σ), the two scans placed by the joint solution or by
this overlap's ICP alone. No Qt here; nothing written (the clouds read through read-only caches)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from cloudet.core.se3 import rotate_vector, transform_point
from cloudet.data.constants import REVIEW_BAND_MM

__all__ = ["FACE_COLOURS", "FaceD", "OverlapLook", "cylinder_review", "face_colour", "face_d_key", "face_key",
           "face_review", "look_at_overlap"]


from cloudet.register.cylinder_surface import cylinder_review
from cloudet.register.overlap_residuals import FaceD, face_d_key, faces_d

FACE_COLOURS = ("#e11d48", "#2563eb", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#65a30d",
                "#9333ea", "#0d9488", "#ea580c", "#4f46e5")  # face A, B, C, … (the faces shown only)
UNFACED = "#9ca3af"  # the ICP's points on no face shown


def face_colour(k: int) -> str:
    """Face k's colour: distinct for every face shown (12 set ones, then hues spread out)."""
    if k < len(FACE_COLOURS):
        return FACE_COLOURS[k]
    import colorsys

    h = (k * 0.618034) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.8)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


@dataclass
class OverlapLook:
    source: str
    target: str
    icp: np.ndarray  # source → target's exported frame
    found: object  # FacesFound (points in the target's exported frame)
    why: str = ""  # why no points / faces


def face_key(rec, params) -> tuple:
    """The key of an overlap's faces (the Pre-check's too): they depend on its ICP result and the clouds only."""
    return (rec.source, rec.target, float(params.voxel_mm), float(params.overlap_mm),
            hashlib.sha256(np.asarray(rec.result.transform, float).tobytes()).hexdigest())


def look_at_overlap(root: str | Path, params, scans, rec, cache: dict | None = None) -> OverlapLook:
    """The ICP's points of the overlap ``rec`` (an EdgeRecord with its result) and their faces."""
    from cloudet.register.overlap_faces import FacesFound, cached_thinned_cloud, overlap_faces

    T = np.asarray(rec.result.transform, float)
    key = face_key(rec, params)
    if cache is not None and key in cache and cache[key][0] is not None and len(cache[key][0].points):
        return OverlapLook(rec.source, rec.target, T, cache[key][0], cache[key][1])
    by_id = {s.id: s for s in scans.scans}
    a, why_a = cached_thinned_cloud(root, by_id[rec.source], params.voxel_mm)
    b, why_b = cached_thinned_cloud(root, by_id[rec.target], params.voxel_mm)
    if a is None or b is None:
        return OverlapLook(rec.source, rec.target, T, FacesFound([], 0), why_a or why_b)
    found = overlap_faces(a, b, T, overlap_mm=float(params.overlap_mm))
    why = "" if found.faces else "no planar patch among the ICP's points"
    if cache is not None:
        cache[key] = (found, why)
    return OverlapLook(rec.source, rec.target, T, found, why)


def _placements(look, placement, T_reg):
    Tt = np.asarray(T_reg[look.target], float)
    transforms = {s: np.asarray(T_reg[s], float) for s in (look.source, look.target)}
    if placement == "alone":
        transforms[look.source] = Tt @ look.icp
    return Tt, transforms


def face_review(root: str | Path, look: OverlapLook, face_index: int, placement: str, snapshot,
                progress=None, *, values=None):
    """The Review of face ``face_index`` (of the faces shown) of the overlap: (Face, {scan: Gap}, to_world) —
    ``to_world(u, v)`` a point of the face in the registered frame. A plane: face_gap_project (the old window's
    Review), the target scan the seed and the source compared with it. A cylinder: its two scans' radial
    differences on the cylinder unrolled (:func:`cylinder_review`). ``placement``: "joint" (both scans as the
    solution in the pose snapshot places them) or "alone" (the source placed by this overlap's ICP onto the target as the
    solution places it). A curved face is not reviewed (ValueError)."""
    from cloudet.register.face_gap import CropCache, face_gap_project
    from cloudet.register.overlap_faces import named_faces

    f = named_faces(look.found)[face_index]
    Tt, transforms = _placements(look, placement, snapshot.pose.transforms)
    band_mm = REVIEW_BAND_MM if values is None else values.review_band_mm
    if f.kind == "cylinder":
        return cylinder_review(root, look, f, transforms, band_mm=band_mm, progress=progress)
    if f.kind != "plane":
        raise ValueError("not for this surface: its shape is not told (a plane or a cylinder is reviewed)")
    k = look.found.faces.index(f)
    on = look.found.points[look.found.labels == k]  # the pick: the face's ICP point nearest its middle
    c = np.asarray(f.centroid, float)
    c = on[int(np.argmin(np.sum((on - c) ** 2, axis=1)))] if len(on) else c
    x = transform_point(Tt, c)
    n = rotate_vector(Tt, np.asarray(f.normal, float))
    up = np.cross(n, [1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.cross(n, [0.0, 1.0, 0.0])
    up /= np.linalg.norm(up)
    same_face = None if values is None else (values.same_plane_mm, values.same_plane_deg)
    face, gaps, _info = face_gap_project(root, look.target, x, -n, up, [look.source], cache=CropCache(read_only=True),
                                         transforms=transforms if placement == "alone" else None, progress=progress,
                                         same_face=same_face, band_mm=band_mm, snapshot=snapshot)
    return face, gaps, lambda u, v: face.to_world(u, v)
