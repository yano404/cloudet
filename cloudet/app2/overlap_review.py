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

__all__ = ["FACE_COLOURS", "OverlapLook", "cylinder_review", "face_colour", "face_key", "face_review",
           "look_at_overlap"]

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


def _placements(look, placement, T_reg):
    Tt = np.asarray(T_reg[look.target], float)
    transforms = {s: np.asarray(T_reg[s], float) for s in (look.source, look.target)}
    if placement == "alone":
        transforms[look.source] = Tt @ look.icp
    return Tt, transforms


def face_review(root: str | Path, look: OverlapLook, face_index: int, placement: str, T_reg: dict,
                progress=None):
    """The Review of face ``face_index`` (of the faces shown) of the overlap: (Face, {scan: Gap}, to_world) —
    ``to_world(u, v)`` a point of the face in the registered frame. A plane: face_gap_project (the old window's
    Review), the target scan the seed and the source compared with it. A cylinder: its two scans' radial
    differences on the cylinder unrolled (:func:`cylinder_review`). ``placement``: "joint" (both scans as the
    solution ``T_reg`` places them) or "alone" (the source placed by this overlap's ICP onto the target as the
    solution places it). A curved face is not reviewed (ValueError)."""
    from cloudet.registration.face_gap import CropCache, face_gap_project
    from cloudet.registration.overlap_faces import named_faces

    f = named_faces(look.found)[face_index]
    Tt, transforms = _placements(look, placement, T_reg)
    if f.kind == "cylinder":
        return cylinder_review(root, look, f, transforms, progress=progress)
    if f.kind != "plane":
        raise ValueError("not for this surface: its shape is not told (a plane or a cylinder is reviewed)")
    k = look.found.faces.index(f)
    on = look.found.points[look.found.labels == k]  # the pick: the face's ICP point nearest its middle
    c = np.asarray(f.centroid, float)
    c = on[int(np.argmin(np.sum((on - c) ** 2, axis=1)))] if len(on) else c
    x = Tt[:3, :3] @ c + Tt[:3, 3]
    n = Tt[:3, :3] @ np.asarray(f.normal, float)
    up = np.cross(n, [1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.cross(n, [0.0, 1.0, 0.0])
    up /= np.linalg.norm(up)
    face, gaps, _info = face_gap_project(root, look.target, x, -n, up, [look.source], cache=CropCache(read_only=True),
                                         transforms=transforms, progress=progress)
    return face, gaps, lambda u, v: face.to_world(u, v)


def _radial_surface(X, p, a, *, cell_mm: float = 10.0, max_deg: float = 10.0, max_rms_mm: float = 0.3):
    """Whether each point's 10 mm cell is planar and faces out from the axis (p, a) within ``max_deg``: the
    cylinder's own points, not a wall or flange it meets (a plane's band keeps its points the same way)."""
    from cloudet.registration.overlap import voxel_key
    from cloudet.registration.overlap_faces import cell_planes

    if not len(X):
        return np.zeros(0, bool)
    keys, c, n, rms, cnt = cell_planes(X, cell_mm)
    d = c - p
    radial = d - np.outer(d @ a, a)
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
    ok = (rms <= max_rms_mm) & (cnt >= 5) & (np.abs(np.einsum("ij,ij->i", n, radial)) >= np.cos(np.radians(max_deg)))
    pos = np.searchsorted(keys, voxel_key(np.floor(X / cell_mm).astype(np.int64)))
    return ok[pos]


def cylinder_review(root, look, f, transforms, *, band_mm: float = 3.0, bin_mm: float = 5.0, progress=None):
    """A cylinder face's Review: each scan's source points near the cylinder (within ``band_mm`` of it, over the
    face's arc and length) as u = the length along its circumference, v = the position along its axis, h = the
    radial difference ρ − r (the cylinder fitted to the ICP's points); the two scans compared as the old window
    compares scans on a face (:func:`cloudet.registration.face_gap.compare_scans`: d per 5 mm bin). The predicted
    1σ of a plane's Review is not given for a cylinder (its geometry is a plane's)."""
    from cloudet.registration.face_gap import MIN_POINTS, Face, compare_scans, read_crop
    from cloudet.registration.scans import scan_cloud_path

    Tt = transforms[look.target]
    R, t = Tt[:3, :3], Tt[:3, 3]
    a = R @ np.asarray(f.normal, float)
    p = R @ np.asarray(f.axis_point, float) + t
    r = float(f.radius_mm)
    k = look.found.faces.index(f)
    own = look.found.points[look.found.labels == k] @ R.T + t  # the face's ICP points, registered
    anchor = R @ np.asarray(f.anchor, float) + t
    d0 = anchor - p
    v0 = float(d0 @ a)
    e1 = d0 - v0 * a
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)

    def uvh(P):
        d = P - p
        v = d @ a - v0
        q = d - np.outer(d @ a, a)
        rho = np.linalg.norm(q, axis=1)
        th = np.arctan2(q @ e2, q @ e1)
        return np.c_[r * th, v, rho - r]

    U = uvh(own)
    lo, hi = U[:, :2].min(axis=0) - 10.0, U[:, :2].max(axis=0) + 10.0
    centre = own.mean(axis=0)
    cube = float(min(1500.0, 2.0 * np.max(np.ptp(own, axis=0)) + 100.0))
    seen = {}
    for s in (look.target, look.source):
        if progress is not None:
            progress(f"reading {s} around the cylinder ...")
        crop = read_crop(scan_cloud_path(root, s), s, transforms[s], centre, cube)
        X = crop.registered(transforms[s])
        Q = uvh(X)
        keep = (np.abs(Q[:, 2]) <= band_mm) & np.all(Q[:, :2] >= lo, axis=1) & np.all(Q[:, :2] <= hi, axis=1)
        keep[keep] = _radial_surface(X[keep], p, a)  # its local surface faces out from the axis (not a flange)
        seen[s] = (Q[keep], np.flatnonzero(keep), "band", None)
    allq = np.vstack([seen[s][0] for s in seen])
    ij = np.floor(allq[:, :2] / bin_mm).astype(np.int64)
    bins, cnt = np.unique(ij, axis=0, return_counts=True)
    bins = bins[cnt >= MIN_POINTS]
    ut = seen[look.target][0]
    mad = float(1.4826 * np.median(np.abs(ut[:, 2] - np.median(ut[:, 2])))) * 1e3 if len(ut) else 0.0
    face = Face(scan=look.target, seed=anchor, origin=anchor, n=e1, u=e2, v=a, bin_mm=bin_mm, n_points=len(ut),
                mad_um=mad, beyond=False, bins_i=bins[:, 0], bins_j=bins[:, 1], h=np.full(len(bins), np.nan),
                uvh=ut, index=np.arange(len(ut)))
    face, gaps = compare_scans(face, seen, pose=None)

    def to_world(u, v):
        th = u / r
        return p + (v + v0) * a + r * (np.cos(th) * e1 + np.sin(th) * e2)

    return face, gaps, to_world
