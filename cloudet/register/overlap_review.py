"""Find overlap surfaces and calculate Review in a specified placement.

Open the crop and surface readers only when an overlap or a face is requested for Review.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.se3 import rotate_vector, transform_point
from cloudet.data.constants import REVIEW_BAND_MM

from cloudet.register.cylinder_surface import cylinder_review

@dataclass
class OverlapLook:
    source: str
    target: str
    icp: np.ndarray  # source → target's exported frame
    found: object  # FacesFound (points in the target's exported frame)
    why: str = ""  # why no points / faces
    has_thinned_clouds: bool = True


def face_key(rec, params) -> tuple:
    """The key of an overlap's faces (the Pre-check's too): they depend on its ICP result and the clouds only."""
    return (rec.source, rec.target, float(params.voxel_mm), float(params.overlap_mm),
            hashlib.sha256(np.asarray(rec.result.transform, float).tobytes()).hexdigest())


def look_at_overlap(root: str | Path, params, scans, rec, cache: dict | None = None) -> OverlapLook:
    """The ICP's points of the overlap ``rec`` (an EdgeRecord with its result) and their faces."""
    from cloudet.register.overlap_faces import OverlapFaceOptions, FacesFound, cached_thinned_cloud, overlap_faces

    T = np.asarray(rec.result.transform, float)
    key = face_key(rec, params)
    if cache is not None and key in cache and cache[key][0] is not None and len(cache[key][0].points):
        return OverlapLook(rec.source, rec.target, T, cache[key][0], cache[key][1])
    by_id = {s.id: s for s in scans.scans}
    a, why_a = cached_thinned_cloud(root, by_id[rec.source], params.voxel_mm)
    b, why_b = cached_thinned_cloud(root, by_id[rec.target], params.voxel_mm)
    if a is None or b is None:
        return OverlapLook(rec.source, rec.target, T, FacesFound([], 0), why_a or why_b, has_thinned_clouds=False)
    found = overlap_faces(a, b, T, options=OverlapFaceOptions(overlap_mm=float(params.overlap_mm)))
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


def review_start_message(root, look, face_index, placement, *, surface="plane"):
    """Tell the operator when Review will read the source files without blocks."""
    from cloudet.data.block_cache import has_source_blocks
    from cloudet.register.overlap_faces import LABELS

    message = f"Reviewing face {LABELS[face_index]} ({placement}) …"
    missing = [scan for scan in (look.source, look.target)
               if not has_source_blocks(root, scan, exact=surface == "cylinder")]
    if missing:
        message += f" Reading the point files for {', '.join(missing)}."
    return message


def face_review(root: str | Path, look: OverlapLook, face_index: int, placement: str, snapshot,
                progress=None, *, values=None, prepare_blocks=None, cancelled=None, compute_backend=None):
    """The Review of face ``face_index`` (of the faces shown) of the overlap: (Face, {scan: Gap}, to_world) —
    ``to_world(u, v)`` a point of the face in the registered frame. A plane: face_gap_project, the target scan the seed and the source compared with it. A cylinder: its two scans' radial
    differences on the cylinder unrolled (:func:`cylinder_review`). ``placement``: "joint" (both scans as the
    solution in the pose snapshot places them) or "alone" (the source placed by this overlap's ICP onto the target as the
    solution places it). A curved face is not reviewed (ValueError)."""
    from cloudet.surfaces.face_crops import CropCache
    from cloudet.surfaces.face_collection import FaceSeed, RegionOptions
    from cloudet.register.face_gap import FaceGapOptions, ReviewPlacement, face_gap_project
    from cloudet.register.overlap_faces import named_faces

    f = named_faces(look.found)[face_index]
    Tt, transforms = _placements(look, placement, snapshot.pose.transforms)
    band_mm = REVIEW_BAND_MM if values is None else values.review_band_mm
    cache = CropCache(exact_blocks=True, prepare_blocks=prepare_blocks, cancelled=cancelled)
    if f.kind == "cylinder":
        return cylinder_review(root, look, f, transforms, band_mm=band_mm, progress=progress, cache=cache)
    if f.kind != "plane":
        raise CalculationRefused("not for this surface: its shape is not told (a plane or a cylinder is reviewed)")
    k = look.found.faces.index(f)
    on = look.found.points[look.found.labels == k]  # the pick: the face's ICP point nearest its middle
    c = np.asarray(f.centroid, float)
    c = on[int(np.argmin(np.sum((on - c) ** 2, axis=1)))] if len(on) else c
    x = transform_point(Tt, c)
    n = rotate_vector(Tt, np.asarray(f.normal, float))
    up = np.cross(n, [1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.cross(n, [0.0, 1.0, 0.0])
    up /= np.linalg.norm(up)
    regions = RegionOptions(band_mm=band_mm) if values is None else RegionOptions(
        band_mm=band_mm, same_face=(values.same_plane_mm, values.same_plane_deg),
    )
    options = FaceGapOptions(regions=regions, compute_backend=compute_backend)
    placed = (ReviewPlacement(transforms, None) if placement == "alone" else
              ReviewPlacement(snapshot.pose.transforms, snapshot.pose))
    face, gaps, _info = face_gap_project(root, FaceSeed(look.target, x, -n, up), [look.source],
                                        cache=cache, progress=progress, options=options, placement=placed)
    return face, gaps, lambda u, v: face.to_world(u, v)
