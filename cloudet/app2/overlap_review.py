"""R3 (12-02): may this ICP overlap be used? First, where the ICP looks: its points (found again from its result)
coloured by the face they lie on, drawn over the two scans; then, for a face chosen, the current window's Review of
that face (:func:`cloudet.registration.face_gap.face_gap_project`: the heights from the scans' common plane, a section
with each scan's points and moving median, each scan's d and 1σ), the two scans placed by the joint solution or by
this overlap's ICP alone. No Qt here; nothing written (the clouds read through read-only caches)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["FACE_COLOURS", "OverlapLook", "face_key", "face_review", "look_at_overlap"]

FACE_COLOURS = ("#e11d48", "#2563eb", "#16a34a", "#d97706", "#7c3aed", "#0891b2")  # face A, B, C, …
UNFACED = "#9ca3af"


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
    from cloudet.registration.overlap_faces import FacesFound, cached_thinned_cloud, overlap_faces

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


def face_review(root: str | Path, look: OverlapLook, face_index: int, placement: str, T_reg: dict,
                progress=None):
    """The Review of face ``face_index`` of the overlap: (Face, gaps, info) of face_gap_project, the target scan
    the seed and the source compared with it. ``placement``: "joint" (both scans as the solution ``T_reg`` places
    them) or "alone" (the source placed by this overlap's ICP onto the target as the solution places it)."""
    from cloudet.registration.face_gap import CropCache, face_gap_project

    f = look.found.faces[face_index]
    Tt = np.asarray(T_reg[look.target], float)
    transforms = {s: np.asarray(T_reg[s], float) for s in (look.source, look.target)}
    if placement == "alone":
        transforms[look.source] = Tt @ look.icp
    on = look.found.points[look.found.labels == face_index]  # the pick: the face's ICP point nearest its middle
    c = np.asarray(f.centroid, float)
    c = on[int(np.argmin(np.sum((on - c) ** 2, axis=1)))] if len(on) else c
    x = Tt[:3, :3] @ c + Tt[:3, 3]
    n = Tt[:3, :3] @ np.asarray(f.normal, float)
    up = np.cross(n, [1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.cross(n, [0.0, 1.0, 0.0])
    up /= np.linalg.norm(up)
    return face_gap_project(root, look.target, x, -n, up, [look.source], cache=CropCache(read_only=True),
                            transforms=transforms, progress=progress)
