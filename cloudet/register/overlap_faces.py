"""Group the ICP correspondences by surface and describe the directions they constrain.

Each scan is fitted independently in the shared grid. Smoothly connected cells form planes,
cylinders or unclassified surfaces. The points and information are read from the cached overlap.

Load the spatial or fitting backend only for the points and shapes this operation needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.data.cloud_identity import cloud_identity
from cloudet.data.files import read_json
from cloudet.data.scans import resolve_cloud_path
from cloudet.data.cache_paths import registration_points_paths
from cloudet.register.constants import (
    OVERLAP_CELL_MM as CELL_MM,
    OVERLAP_CYLINDER_DEG as CYLINDER_DEG,
    OVERLAP_FACE_DEG as FACE_DEG,
    OVERLAP_GROW_DEG as GROW_DEG,
    OVERLAP_MIN_CELL_POINTS as MIN_CELL_POINTS,
    OVERLAP_MIN_SHARE as MIN_SHARE,
    OVERLAP_PLANAR_RMS_MM as PLANAR_RMS_MM,
    OVERLAP_PLANE_DEG as PLANE_DEG,
    OVERLAP_SPLIT_SPAN_MM as SPLIT_SPAN_MM,
)
from cloudet.data.constants import ICP_NORMAL_RADIUS_MM, ICP_ROBUST_K_MM, OVERLAP_RADIUS_MM
from cloudet.core.se3 import transform_rows
from cloudet.register.overlap_analysis import voxel_key
from cloudet.data.formats import load_cache

__all__ = ["FacesFound", "LABELS", "OverlapFace", "OverlapFaceOptions", "cached_thinned_cloud", "cell_planes",
           "directions", "face_hint",
           "icp_points", "named_faces", "overlap_faces"]

NULL_REL = 1e-12  # information below this share of the largest: a direction not held at all (1σ ∞)


@dataclass(frozen=True)
class OverlapFace:
    normal: tuple  # unit, the target's exported frame: a plane's normal; a cylinder's axis; a curved one's mean normal
    n_points: int
    centroid: tuple
    kind: str = "plane"  # plane | cylinder | curved (its shape not told)
    radius_mm: float | None = None  # a cylinder's
    axis_point: tuple | None = None  # a point on a cylinder's axis
    spread_deg: float = 0.0  # how far its cells' normals spread (about the plane's normal / out of the axis' plane)
    anchor: tuple | None = None  # one of its points (a label put there lies on the face)

    @property
    def axis(self) -> tuple:
        return self.normal


@dataclass(frozen=True)
class FacesFound:
    faces: list  # OverlapFace, most points first
    n_overlap: int  # the ICP's points (inliers)
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # the ICP's points, the target's frame
    labels: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # each one's face (index), -1: on none
    n_correspondences: int = 0
    rms_um: float | None = None
    version: object = field(default_factory=object, init=False, repr=False, compare=False)


def cached_thinned_cloud(root: str | Path, scan, voxel_mm: float, should_stop=None):
    """(the ICP's thinned cloud of ``scan``, why not): the cloud only when its cache is there and is of the scan's
    cloud file now. Nothing is written (the cloud's identity is read without remembering it)."""
    from cloudet.register.overlap_cache import same_cloud

    root = Path(root)
    npy, meta = registration_points_paths(root, scan.id, voxel_mm)
    if not (npy.is_file() and meta.is_file()):
        return None, f"{scan.id}'s thinned cloud is not cached (Compute overlaps makes it)"
    try:
        ply = resolve_cloud_path(root, scan)
    except (OSError, ValueError) as e:
        return None, f"{scan.id}'s cloud file cannot be found ({e})"
    if not Path(ply).is_file():
        return None, f"{scan.id}'s cloud file cannot be found ({ply})"
    try:
        fp = cloud_identity(ply, memo_dir=npy.parent, write_memo=False, should_stop=should_stop)
        if not same_cloud(load_cache(meta, "register_points", 1), fp, root, scan):
            return None, f"{scan.id}'s thinned cloud is of another cloud (Compute overlaps makes it again)"
        return np.load(npy), ""
    except Exception as e:  # noqa: BLE001 - an explanation only: said, never stops the Pre-check
        return None, f"{scan.id}'s thinned cloud cannot be read ({type(e).__name__}: {e})"


def icp_points(src_xyz, tgt_xyz, icp_transform, *, overlap_mm: float = OVERLAP_RADIUS_MM, robust_k_mm: float = ICP_ROBUST_K_MM,
               normal_radius_mm: float = ICP_NORMAL_RADIUS_MM):
    """The ICP's last step again: (inliers' source points placed in the target's frame, their target normals,
    their point-to-plane residuals, how many correspondences)."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    A = np.asarray(tgt_xyz, float)
    T = np.asarray(icp_transform, float)
    B = transform_rows(T, np.asarray(src_xyz, float))
    if len(A) == 0 or len(B) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), 0
    d, j = cKDTree(A).query(B, distance_upper_bound=overlap_mm)
    ok = np.isfinite(d)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(A - A.mean(axis=0)))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=float(normal_radius_mm), max_nn=30))
    n = np.asarray(pc.normals)[j[ok]]
    r = np.einsum("ij,ij->i", B[ok] - A[j[ok]], n)
    inl = np.abs(r) <= robust_k_mm
    return B[ok][inl], n[inl], r[inl], int(ok.sum())


def cell_planes(pts, cell_mm: float = CELL_MM):
    """Per ``cell_mm`` cell of ``pts`` alone: (keys, centroid, normal, RMS about the plane, count)."""
    pts = np.asarray(pts, float)
    k = voxel_key(np.floor(pts / cell_mm).astype(np.int64))
    keys, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    V = len(keys)
    s1 = np.stack([np.bincount(inv, pts[:, i], minlength=V) for i in range(3)], axis=1)
    s2 = np.zeros((V, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            s2[:, a, b] = s2[:, b, a] = np.bincount(inv, pts[:, a] * pts[:, b], minlength=V)
    c = s1 / cnt[:, None]
    cov = s2 / cnt[:, None, None] - c[:, :, None] * c[:, None, :]
    w, v = np.linalg.eigh(cov)
    return keys, c, v[:, :, 0], np.sqrt(np.clip(w[:, 0], 0, None)), cnt


@dataclass(frozen=True)
class OverlapFaceOptions:
    """Set the spatial and angular thresholds for classifying overlap surfaces."""

    overlap_mm: float = OVERLAP_RADIUS_MM
    cell_mm: float = CELL_MM
    max_deg: float = FACE_DEG
    grow_deg: float = GROW_DEG
    plane_deg: float = PLANE_DEG
    cylinder_deg: float = CYLINDER_DEG


def overlap_faces(
    src_xyz,
    tgt_xyz,
    icp_transform,
    *,
    overlap_mm: float = OverlapFaceOptions.overlap_mm,
    cell_mm: float = OverlapFaceOptions.cell_mm,
    max_deg: float = OverlapFaceOptions.max_deg,
    grow_deg: float = OverlapFaceOptions.grow_deg,
    plane_deg: float = OverlapFaceOptions.plane_deg,
    cylinder_deg: float = OverlapFaceOptions.cylinder_deg,
    options: OverlapFaceOptions | None = None,
) -> FacesFound:
    """The ICP's points of the overlap (the target's frame) and their faces, most points first.

    The planar cells (each scan's points of the 10 mm cell alone planar, the two scans' planes within ``max_deg``)
    are joined to their neighbours (26) whose normals differ by no more than ``grow_deg``: a face grows over a
    smooth surface, a plane or a cylinder alike. Each face is then told: its cells' normals spread by no more than
    ``plane_deg`` about their mean → a plane; they all lie within ``cylinder_deg`` of one plane (⟂ one axis) → a
    cylinder (its axis and radius fitted to its points: :func:`cloudet.core.cylinder.refine_cylinder_geometric`);
    else a curved surface whose shape is not told."""
    if options is None:
        options = OverlapFaceOptions(
            overlap_mm=overlap_mm,
            cell_mm=cell_mm,
            max_deg=max_deg,
            grow_deg=grow_deg,
            plane_deg=plane_deg,
            cylinder_deg=cylinder_deg,
        )
    pts, _n, r, n_corr = icp_points(src_xyz, tgt_xyz, icp_transform, overlap_mm=options.overlap_mm)
    labels = np.full(len(pts), -1, int)
    rms = float(np.sqrt(np.mean(r ** 2))) * 1e3 if len(r) else None
    if not len(pts):
        return FacesFound([], 0, pts, labels, n_corr, rms)
    grid = _make_grid(pts, src_xyz, tgt_xyz, icp_transform, options.cell_mm, options.max_deg)
    faces = _separate_shapes(grid, pts, options.cell_mm, options.grow_deg, options.plane_deg, options.cylinder_deg)
    faces.sort(key=lambda part: -part[1].n_points)
    labels_by_cell = np.full(len(grid.keys), -1, int)
    for rank, (members, _face) in enumerate(faces):
        labels_by_cell[members] = rank
    return FacesFound([face for _, face in faces], len(pts), pts, labels_by_cell[grid.membership], n_corr, rms)


@dataclass(frozen=True)
class _OverlapGrid:
    keys: np.ndarray
    coordinates: np.ndarray
    planar: np.ndarray
    normals: np.ndarray
    centers: np.ndarray
    counts: np.ndarray
    membership: np.ndarray


# Cover each pair of neighbouring cells once when traversing all members.
_NEIGHBOR_OFFSETS = [np.array(offset) for offset in ((x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1)
                                                     for z in (-1, 0, 1)) if offset > (0, 0, 0)]


def _make_grid(points, source, target, transform, cell_mm, max_deg):
    """Fit both scans in the ICP cells and retain their shared planar support."""
    T = np.asarray(transform, float)
    target_points = np.asarray(target, float)
    source_points = transform_rows(T, np.asarray(source, float))
    ijk_p = np.floor(points / cell_mm).astype(np.int64)
    kp = voxel_key(ijk_p)
    cells, first, inv, cnt = np.unique(kp, return_index=True, return_inverse=True, return_counts=True)
    cos = np.cos(np.radians(max_deg))
    fits = []
    for scan_points in (target_points, source_points):  # each scan's own points of the cells (only those near the ICP's points)
        kk = voxel_key(np.floor(scan_points / cell_mm).astype(np.int64))
        sel = np.isin(kk, cells)
        fits.append(cell_planes(scan_points[sel], cell_mm) if sel.any() else None)
    n_cells = len(cells)
    planar = np.zeros(n_cells, bool)
    normals = np.zeros((n_cells, 3))
    centres = np.zeros((n_cells, 3))
    if fits[0] is not None and fits[1] is not None:
        ia = np.clip(np.searchsorted(fits[0][0], cells), 0, len(fits[0][0]) - 1)
        ib = np.clip(np.searchsorted(fits[1][0], cells), 0, len(fits[1][0]) - 1)
        hit = (fits[0][0][ia] == cells) & (fits[1][0][ib] == cells)
        na, nb = fits[0][2][ia], fits[1][2][ib]
        planar = (hit & (fits[0][3][ia] <= PLANAR_RMS_MM) & (fits[1][3][ib] <= PLANAR_RMS_MM)
                  & (fits[0][4][ia] >= MIN_CELL_POINTS) & (fits[1][4][ib] >= MIN_CELL_POINTS)
                  & (np.abs(np.einsum("ij,ij->i", na, nb)) >= cos))
        normals, centres = na, fits[0][1][ia]
    return _OverlapGrid(cells, ijk_p[first], planar, normals, centres, cnt, inv)


def _connected_cells(grid, members, angle):
    """The connected parts of ``members`` (cell indices): neighbours (26) whose normals differ ≤ angle."""
    members = np.asarray(sorted(members), int)
    if not len(members):
        return []
    n_cells = len(grid.keys)
    mine = np.zeros(n_cells, bool)
    mine[members] = True
    parent = {int(i): int(i) for i in members}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cos_g = np.cos(np.radians(angle))
    for offset in _NEIGHBOR_OFFSETS:
        k2 = voxel_key(grid.coordinates[members] + offset)
        pos = np.clip(np.searchsorted(grid.keys, k2), 0, n_cells - 1)
        ok = (grid.keys[pos] == k2) & mine[pos]
        for i, j in zip(members[ok], pos[ok]):
            if abs(float(grid.normals[i] @ grid.normals[j])) >= cos_g:
                ri, rj = find(int(i)), find(int(j))
                if ri != rj:
                    parent[ri] = rj
    parts: dict = {}
    for i in members:
        parts.setdefault(find(int(i)), []).append(int(i))
    return [np.array(v, int) for v in parts.values()]


def _classify_surface(grid, points, members, plane_deg, cylinder_deg):
    w = grid.counts[members].astype(float)
    nn = grid.normals[members] * np.sign(grid.normals[members] @ grid.normals[members[np.argmax(w)]])[:, None]  # one side
    M = (nn * w[:, None]).T @ nn / w.sum()
    lam, vec = np.linalg.eigh(M)  # ascending
    own = points[np.isin(grid.membership, members)]
    anchor = tuple(own[np.argmin(np.sum((own - own.mean(axis=0)) ** 2, axis=1))])
    n_pts = int(w.sum())
    spread_plane = float(np.degrees(np.arcsin(min(1.0, np.sqrt(max(lam[0] + lam[1], 0.0))))))
    spread_axis = float(np.degrees(np.arcsin(min(1.0, np.sqrt(max(lam[0], 0.0))))))
    if spread_plane <= plane_deg or len(members) < 3:
        return OverlapFace(tuple(vec[:, 2]), n_pts, tuple(own.mean(axis=0)), "plane", spread_deg=spread_plane,
                           anchor=anchor)
    if spread_axis <= cylinder_deg:
        cyl = _fit_cylinder(own, grid.centers[members], nn, vec[:, 0])
        if cyl is not None:
            return OverlapFace(tuple(cyl.direction), n_pts, tuple(own.mean(axis=0)), "cylinder",
                               radius_mm=float(cyl.radius_mm), axis_point=tuple(cyl.point),
                               spread_deg=spread_axis, anchor=anchor)
    return OverlapFace(tuple(vec[:, 2]), n_pts, tuple(own.mean(axis=0)), "curved", spread_deg=spread_plane,
                       anchor=anchor)


def _wide_plane(grid, members, normal, cell_mm) -> bool:
    """A plane part wide both ways in its plane (≥ SPLIT_SPAN_MM), not a strip of a curved surface."""
    nrm = np.asarray(normal, float)
    u = np.cross(nrm, [1.0, 0.0, 0.0] if abs(nrm[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(nrm, u)
    c = grid.centers[members]
    return min(float(np.ptp(c @ u)), float(np.ptp(c @ v))) + cell_mm >= SPLIT_SPAN_MM


def _separate_shapes(grid, points, cell_mm, grow_deg, plane_deg, cylinder_deg):
    # one face, one shape: a part grown over smooth turns that is no plane nor cylinder (walls joined by a
    # fillet, a plane tangent to a cylinder, planes a few degrees apart) is split again — its plane parts (grown
    # within plane_deg, wide both ways) taken out, the rest grown again and told on its own
    final = []
    for m in _connected_cells(grid, np.flatnonzero(grid.planar), grow_deg):
        f = _classify_surface(grid, points, m, plane_deg, cylinder_deg)
        if f.kind != "curved":
            final.append((m, f))
            continue
        taken = []
        for sub in _connected_cells(grid, m, plane_deg):
            g = _classify_surface(grid, points, sub, plane_deg, cylinder_deg)
            if g.kind == "plane" and len(sub) >= 3 and _wide_plane(grid, sub, g.normal, cell_mm):
                final.append((sub, g))
                taken.extend(sub.tolist())
        rest = np.setdiff1d(m, np.array(taken, int))
        for r in _connected_cells(grid, rest, grow_deg):
            final.append((r, _classify_surface(grid, points, r, plane_deg, cylinder_deg)))
    return final


def _fit_cylinder(points, centres, normals, axis):
    """A cylinder through a face's points: the axis the cells' normals are ⟂ to, its point and radius from the
    cells' centres seen along the axis (a circle), refined on the points; None when it does not fit."""
    from cloudet.core.cylinder import Cylinder, refine_cylinder_geometric

    a = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    x, y = centres @ u, centres @ v
    Am = np.c_[2 * x, 2 * y, np.ones_like(x)]
    try:
        (cx, cy, c), *_ = np.linalg.lstsq(Am, x ** 2 + y ** 2, rcond=None)
    except np.linalg.LinAlgError:
        return None
    r2 = c + cx ** 2 + cy ** 2
    if not np.isfinite(r2) or r2 <= 0:
        return None
    p0 = cx * u + cy * v + (centres.mean(axis=0) @ a) * a
    try:
        cyl = refine_cylinder_geometric(points, Cylinder(p0, a, 2 * float(np.sqrt(r2))), max_points=20_000)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not np.isfinite(cyl.radius_mm) or cyl.radius_mm > 5000:
        return None
    if float(np.sqrt(np.mean(cyl.residuals(points) ** 2))) > PLANAR_RMS_MM:  # e.g. two planes a few degrees apart
        return None
    return cyl


def _t_information(information: np.ndarray, weight_scale: float) -> np.ndarray:
    """The translation information with the rotation marginalised (the overlap as the adjustment weighs it)."""
    H = np.asarray(information, float) * weight_scale
    Hrr, Hrt, Htt = H[:3, :3], H[:3, 3:], H[3:, 3:]
    return Htt - Hrt.T @ np.linalg.pinv(Hrr) @ Hrt


def _sigma_along(u, lam, vec) -> float:
    """1σ (µm) along ``u`` from the information's eigen-decomposition; ∞ when ``u`` has a part in a direction
    not held at all."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    held = lam > NULL_REL * max(float(lam.max()), 0.0)
    comp = vec.T @ u
    if np.any(np.abs(comp[~held]) > 1e-9):
        return float("inf")
    return float(np.sqrt(np.sum(comp[held] ** 2 / lam[held]))) * 1e3


def _set_name(st, labels) -> str:
    """A set of parallel faces: "face A", or "faces A·C" (one direction held by both)."""
    return f"face {labels[st[0]]}" if len(st) == 1 else "faces " + "·".join(labels[k] for k in st)


def _axis_hint(n) -> str:
    n = np.asarray(n, float)
    i = int(np.argmax(np.abs(n)))
    return f"n ≈ {'+' if n[i] >= 0 else '-'}{'xyz'[i]}" + ("" if abs(n[i]) > 0.9 else f" ({abs(n[i]):.2f})")


def _deg(c: float) -> float:
    return float(np.degrees(np.arccos(min(abs(c), 1.0))))


LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def face_hint(f: OverlapFace, R=None) -> str:
    """A face in words: "plane n ≈ +x", "cylinder axis ≈ +y, r 104 mm", "curved"."""
    R = np.eye(3) if R is None else np.asarray(R, float)[:3, :3]
    v = R @ np.asarray(f.normal, float)
    if f.kind == "plane":
        return f"plane {_axis_hint(v)}"
    if f.kind == "cylinder":
        return f"cylinder axis ≈ {_axis_hint(v).replace('n ≈ ', '')}, r {f.radius_mm:.0f} mm"
    return "curved (shape not told)"


def named_faces(found) -> list:
    """The faces shown (named A, B, …, coloured): those holding at least MIN_SHARE of the ICP's points."""
    total = max(found.n_overlap, 1)
    return [f for f in found.faces if f.n_points / total >= MIN_SHARE][:len(LABELS)]


def _sigma_across(axis, lam, vec) -> float:
    """The largest 1σ (µm) across a cylinder: over the directions ⟂ its axis."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    return max(_sigma_along(np.cos(t) * u + np.sin(t) * v, lam, vec) for t in np.linspace(0, np.pi, 36, endpoint=False))


def directions(information, weight_scale: float, found, *, to_world=None) -> dict:
    """Describe the supported directions and translation uncertainty of an overlap.

    Parallel planes support their normal and cylinders support directions
    across their axis. Use ``to_world`` to express direction hints in registered axes.
    """
    if not isinstance(found, FacesFound):
        found = FacesFound(list(found), sum(f.n_points for f in found))
    lam, vec = np.linalg.eigh(_t_information(information, weight_scale))
    held = lam > NULL_REL * max(float(lam.max()), 0.0)
    sig = sorted(float(np.sqrt(1.0 / x)) * 1e3 if h else float("inf") for x, h in zip(lam, held))
    weak = vec[:, int(np.argmin(lam))]  # the least information: the weakest (a null direction first)
    weak_sig = sig[-1]
    total = max(found.n_overlap, 1)
    shown = named_faces(found)
    R = np.eye(3) if to_world is None else np.asarray(to_world, float)[:3, :3]
    face_rows = [(f"face {LABELS[k]}", face_hint(f, R), f.n_points / total) for k, f in enumerate(shown)]
    sets = _parallel_faces(shown)
    holds = []
    for group in sets:
        face = shown[group[0]]
        if face.kind == "plane":
            holds.append((_set_name(group, LABELS), _sigma_along(face.normal, lam, vec), "plane"))
        else:
            holds.append((_set_name(group, LABELS), _sigma_across(face.normal, lam, vec), "cylinder"))
    text = _weakest_hint(shown, sets, weak, R)
    return {"faces": face_rows, "holds": holds, "weakest": (text, weak_sig), "sigmas_um": tuple(sig),
            "n_overlap": found.n_overlap}


def _parallel_faces(shown):
    """Group planes and cylinders with parallel normals or axes, in display order."""
    cos = np.cos(np.radians(FACE_DEG))
    sets: list[list[int]] = []
    for k, f in enumerate(shown):
        if f.kind == "curved":
            continue
        for st in sets:
            g = shown[st[0]]
            if g.kind == f.kind and abs(float(np.asarray(g.normal) @ np.asarray(f.normal))) >= cos:
                st.append(k)
                break
        else:
            sets.append([k])
    return sets[:3]


def _weakest_hint(shown, sets, weak, rotation):
    """Describe the weakest direction relative to the overlap's fitted faces."""
    planes = [(np.asarray(shown[st[0]].normal), _set_name(st, LABELS)) for st in sets if shown[st[0]].kind == "plane"]
    cyls = [(np.asarray(shown[st[0]].normal), _set_name(st, LABELS)) for st in sets if shown[st[0]].kind == "cylinder"]
    for a, nm in cyls:  # along a cylinder's axis: nothing on it holds that way
        if abs(float(weak @ a)) > 0.9:
            return f"along the axis of {nm}"
    if not planes and not cyls:
        return f"along ≈ {_axis_hint(rotation @ weak).replace('n ≈ ', '')} of the registered frame"
    if not planes:
        a, nm = cyls[0]
        return f"{_deg(abs(float(weak @ a))):.0f}° from the axis of {nm}"
    normals = [normal for normal, _ in planes]
    names = [name for _, name in planes]
    dots = [abs(float(weak @ normal)) for normal in normals]
    closest = int(np.argmax(dots))
    if dots[closest] > 0.9:
        return f"near the normal of {names[closest]}"
    if len(normals) >= 2:
        intersection = np.cross(normals[0], normals[1])
        magnitude = np.linalg.norm(intersection)
        if magnitude > 0.3 and abs(float(weak @ intersection / magnitude)) > 0.9:
            return f"along the line where {names[0]} and {names[1]} meet"
    if all(dot < 0.3 for dot in dots):
        return f"along {names[0]}" if len(normals) == 1 else "along all the planes"
    if len(normals) == 1:
        return f"{_deg(dots[0]):.0f}° from the normal of {names[0]}"
    return "across the planes (" + ", ".join(f"{_deg(dot):.0f}° from the normal of {name}"
                                            for dot, name in zip(dots, names)) + ")"
