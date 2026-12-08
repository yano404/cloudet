"""The points an ICP overlap rests on and their faces (layout design R3, R4, 12-02): which points the ICP used, grouped
into the faces they lie on; an overlap is written by those faces ("1 face (n ≈ +x): holds its normal").

The ICP's points are found again from its result, not stored: the source's thinned points placed by the overlap's
ICP transform, each with its nearest target point within ``overlap_mm`` (a correspondence) and kept when its
point-to-plane distance is within the Tukey width (0.2 mm), the target's normals estimated within 5 mm — the last
step of :func:`cloudet.registration.icp.pair_icp`. This reproduces the correspondence count and RMS stored in the edge cache.

Their faces (newgui_4 part 7): 10 mm cells of those points; in each, a plane fitted on each scan's points of the
cell alone, both planar (RMS ≤ 0.3 mm, at least 10 points) and facing the same way (10°); the cells grouped by
normal (10°) and plane (20 mm). (A plane fitted on a cell and its 26 neighbours — 3 cells wide — mixes the faces
at every edge and step: at 20 mm almost no cell of these overlaps passed.) A face's share is of the ICP's points.
Read from the ICP's thinned clouds, only when they are cached (nothing is written here). The directions come from
the overlap's information as the adjustment weighs it (including the shared overlap error, the overlaps' weight scale applied), the
rotation marginalised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.project.rules import ICP_NORMAL_RADIUS_MM, ICP_ROBUST_K_MM
from cloudet.registration.se3 import transform_rows
from cloudet.registration.overlap import voxel_key
from cloudet.project.formats import load_cache

__all__ = ["FacesFound", "LABELS", "OverlapFace", "cached_thinned_cloud", "cell_planes", "directions", "face_hint",
           "icp_points", "named_faces", "overlap_faces"]

FACE_DEG = 10.0  # the two scans' planes of one cell face the same way within this
FACE_MM = 20.0
CELL_MM = 10.0
GROW_DEG = 10.0  # neighbouring cells join when their normals differ by no more: a cylinder of r ≥ ~80 mm grows whole (newgui_5)
PLANE_DEG = 3.0  # a face whose cells' normals spread by no more about their mean is a plane
CYLINDER_DEG = 3.0  # one whose normals leave a plane by no more (they all ⟂ one axis) is a cylinder
SPLIT_SPAN_MM = 30.0  # a plane part taken out of a curved one is at least this wide both ways (not a strip)
PLANAR_RMS_MM = 0.3
MIN_CELL_POINTS = 10
MIN_SHARE = 0.02  # a face holding less of the ICP's points than this is not named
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


def cached_thinned_cloud(root: str | Path, scan, voxel_mm: float, should_stop=None):
    """(the ICP's thinned cloud of ``scan``, why not): the cloud only when its cache is there and is of the scan's
    cloud file now. Nothing is written (the cloud's identity is read without remembering it)."""
    from cloudet.project.cloud_identity import cloud_identity
    from cloudet.project.files import read_json
    from cloudet.registration.edge_cache import same_cloud
    from cloudet.registration.scans import resolve_cloud_path

    root = Path(root)
    cache = root / "scans" / scan.id / "cache"
    npy, meta = cache / f"register_v{voxel_mm:g}.npy", cache / f"register_v{voxel_mm:g}.json"
    if not (npy.is_file() and meta.is_file()):
        return None, f"{scan.id}'s thinned cloud is not cached (Compute overlaps makes it)"
    try:
        ply = resolve_cloud_path(root, scan)
    except (OSError, ValueError) as e:
        return None, f"{scan.id}'s cloud file cannot be found ({e})"
    if not Path(ply).is_file():
        return None, f"{scan.id}'s cloud file cannot be found ({ply})"
    try:
        fp = cloud_identity(ply, memo_dir=cache, write_memo=False, should_stop=should_stop)
        if not same_cloud(load_cache(meta, "register_points", 1), fp, root, scan):
            return None, f"{scan.id}'s thinned cloud is of another cloud (Compute overlaps makes it again)"
        return np.load(npy), ""
    except Exception as e:  # noqa: BLE001 - an explanation only: said, never stops the Pre-check
        return None, f"{scan.id}'s thinned cloud cannot be read ({type(e).__name__}: {e})"


def icp_points(src_xyz, tgt_xyz, icp_transform, *, overlap_mm: float = 3.0, robust_k_mm: float = ICP_ROBUST_K_MM,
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


def overlap_faces(src_xyz, tgt_xyz, icp_transform, *, overlap_mm: float = 3.0, cell_mm: float = CELL_MM,
                  max_deg: float = FACE_DEG, grow_deg: float = GROW_DEG, plane_deg: float = PLANE_DEG,
                  cylinder_deg: float = CYLINDER_DEG) -> FacesFound:
    """The ICP's points of the overlap (the target's frame) and their faces, most points first.

    The planar cells (each scan's points of the 10 mm cell alone planar, the two scans' planes within ``max_deg``)
    are joined to their neighbours (26) whose normals differ by no more than ``grow_deg``: a face grows over a
    smooth surface, a plane or a cylinder alike. Each face is then told: its cells' normals spread by no more than
    ``plane_deg`` about their mean → a plane; they all lie within ``cylinder_deg`` of one plane (⟂ one axis) → a
    cylinder (its axis and radius fitted to its points: :func:`cloudet.core.cylinder.refine_cylinder_geometric`);
    else a curved surface whose shape is not told."""
    pts, _n, r, n_corr = icp_points(src_xyz, tgt_xyz, icp_transform, overlap_mm=overlap_mm)
    labels = np.full(len(pts), -1, int)
    rms = float(np.sqrt(np.mean(r ** 2))) * 1e3 if len(r) else None
    if not len(pts):
        return FacesFound([], 0, pts, labels, n_corr, rms)
    T = np.asarray(icp_transform, float)
    A = np.asarray(tgt_xyz, float)
    B = transform_rows(T, np.asarray(src_xyz, float))
    ijk_p = np.floor(pts / cell_mm).astype(np.int64)
    kp = voxel_key(ijk_p)
    cells, first, inv, cnt = np.unique(kp, return_index=True, return_inverse=True, return_counts=True)
    cos = np.cos(np.radians(max_deg))
    fits = []
    for P in (A, B):  # each scan's own points of the cells (only those near the ICP's points)
        kk = voxel_key(np.floor(P / cell_mm).astype(np.int64))
        sel = np.isin(kk, cells)
        fits.append(cell_planes(P[sel], cell_mm) if sel.any() else None)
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
    ijk = ijk_p[first]
    offs = [np.array(o) for o in ((dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1))
            if o > (0, 0, 0)]

    def grow(members, angle):
        """The connected parts of ``members`` (cell indices): neighbours (26) whose normals differ ≤ angle."""
        members = np.asarray(sorted(members), int)
        if not len(members):
            return []
        mine = np.zeros(n_cells, bool)
        mine[members] = True
        parent = {int(i): int(i) for i in members}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        cos_g = np.cos(np.radians(angle))
        for off in offs:
            k2 = voxel_key(ijk[members] + off)
            pos = np.clip(np.searchsorted(cells, k2), 0, n_cells - 1)
            ok = (cells[pos] == k2) & mine[pos]
            for i, j in zip(members[ok], pos[ok]):
                if abs(float(normals[i] @ normals[j])) >= cos_g:
                    ri, rj = find(int(i)), find(int(j))
                    if ri != rj:
                        parent[ri] = rj
        parts: dict = {}
        for i in members:
            parts.setdefault(find(int(i)), []).append(int(i))
        return [np.array(v, int) for v in parts.values()]

    def classify(m):
        w = cnt[m].astype(float)
        nn = normals[m] * np.sign(normals[m] @ normals[m[np.argmax(w)]])[:, None]  # one side
        M = (nn * w[:, None]).T @ nn / w.sum()
        lam, vec = np.linalg.eigh(M)  # ascending
        own = pts[np.isin(inv, m)]
        anchor = tuple(own[np.argmin(np.sum((own - own.mean(axis=0)) ** 2, axis=1))])
        n_pts = int(w.sum())
        spread_plane = float(np.degrees(np.arcsin(min(1.0, np.sqrt(max(lam[0] + lam[1], 0.0))))))
        spread_axis = float(np.degrees(np.arcsin(min(1.0, np.sqrt(max(lam[0], 0.0))))))
        if spread_plane <= plane_deg or len(m) < 3:
            return OverlapFace(tuple(vec[:, 2]), n_pts, tuple(own.mean(axis=0)), "plane", spread_deg=spread_plane,
                               anchor=anchor)
        if spread_axis <= cylinder_deg:
            cyl = _fit_cylinder(own, centres[m], nn, vec[:, 0])
            if cyl is not None:
                return OverlapFace(tuple(cyl.direction), n_pts, tuple(own.mean(axis=0)), "cylinder",
                                   radius_mm=float(cyl.radius_mm), axis_point=tuple(cyl.point),
                                   spread_deg=spread_axis, anchor=anchor)
        return OverlapFace(tuple(vec[:, 2]), n_pts, tuple(own.mean(axis=0)), "curved", spread_deg=spread_plane,
                           anchor=anchor)

    def wide(m, normal) -> bool:
        """A plane part wide both ways in its plane (≥ SPLIT_SPAN_MM), not a strip of a curved surface."""
        nrm = np.asarray(normal, float)
        u = np.cross(nrm, [1.0, 0.0, 0.0] if abs(nrm[0]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(nrm, u)
        c = centres[m]
        return min(float(np.ptp(c @ u)), float(np.ptp(c @ v))) + cell_mm >= SPLIT_SPAN_MM

    # one face, one shape: a part grown over smooth turns that is no plane nor cylinder (walls joined by a
    # fillet, a plane tangent to a cylinder, planes a few degrees apart) is split again — its plane parts (grown
    # within plane_deg, wide both ways) taken out, the rest grown again and told on its own
    final = []
    for m in grow(np.flatnonzero(planar), grow_deg):
        f = classify(m)
        if f.kind != "curved":
            final.append((m, f))
            continue
        taken = []
        for sub in grow(m, plane_deg):
            g = classify(sub)
            if g.kind == "plane" and len(sub) >= 3 and wide(sub, g.normal):
                final.append((sub, g))
                taken.extend(sub.tolist())
        rest = np.setdiff1d(m, np.array(taken, int))
        for r in grow(rest, grow_deg):
            final.append((r, classify(r)))
    final.sort(key=lambda mf: -mf[1].n_points)
    cell_face = np.full(n_cells, -1, int)
    for rank, (m, _f) in enumerate(final):
        cell_face[m] = rank
    return FacesFound([f for _m, f in final], len(pts), pts, cell_face[inv], n_corr, rms)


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
    """What an overlap holds and where it is weakest, by its faces. ``found``: :class:`FacesFound` (or a list of
    faces: their points are then the whole). Returns {"faces": [(label, its kind and direction in words, share of
    the ICP's points)] (the faces shown), "holds": [(name, 1σ µm, kind)] — a set of parallel planes holds its normal,
    a cylinder (or cylinders with parallel axes) holds across its axis; a curved face holds nothing named —
    "weakest": (text, 1σ µm), "sigmas_um": (3 principal 1σ, smallest first; ∞ for a direction not held)}.
    ``to_world``: a rotation to write the directions' hint in (the registered frame); the target's frame otherwise."""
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
    # the directions held: one per set of parallel planes, one per set of cylinders with parallel axes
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
    sets = sets[:3]
    holds = []
    for st in sets:
        f = shown[st[0]]
        if f.kind == "plane":
            holds.append((_set_name(st, LABELS), _sigma_along(f.normal, lam, vec), "plane"))
        else:
            holds.append((_set_name(st, LABELS), _sigma_across(f.normal, lam, vec), "cylinder"))
    planes = [(np.asarray(shown[st[0]].normal), _set_name(st, LABELS)) for st in sets if shown[st[0]].kind == "plane"]
    cyls = [(np.asarray(shown[st[0]].normal), _set_name(st, LABELS)) for st in sets if shown[st[0]].kind == "cylinder"]
    text = ""
    for a, nm in cyls:  # along a cylinder's axis: nothing on it holds that way
        if abs(float(weak @ a)) > 0.9:
            text = f"along the axis of {nm}"
            break
    if text:
        pass
    elif not planes and not cyls:
        text = f"along ≈ {_axis_hint(R @ weak).replace('n ≈ ', '')} of the registered frame"
    elif not planes:
        a, nm = cyls[0]
        text = f"{_deg(abs(float(weak @ a))):.0f}° from the axis of {nm}"
    else:
        ns = [n for n, _ in planes]
        names = [nm for _, nm in planes]
        dots = [abs(float(weak @ n)) for n in ns]
        k = int(np.argmax(dots))
        if dots[k] > 0.9:
            text = f"near the normal of {names[k]}"
        elif len(ns) >= 2 and np.linalg.norm(np.cross(ns[0], ns[1])) > 0.3 and \
                abs(float(weak @ np.cross(ns[0], ns[1]) / np.linalg.norm(np.cross(ns[0], ns[1])))) > 0.9:
            text = f"along the line where {names[0]} and {names[1]} meet"
        elif all(d < 0.3 for d in dots):
            text = f"along {names[0]}" if len(ns) == 1 else "along all the planes"
        elif len(ns) == 1:
            text = f"{_deg(dots[0]):.0f}° from the normal of {names[0]}"
        else:
            text = "across the planes (" + ", ".join(f"{_deg(d):.0f}° from the normal of {nm}"
                                                     for d, nm in zip(dots, names)) + ")"
    return {"faces": face_rows, "holds": holds, "weakest": (text, weak_sig), "sigmas_um": tuple(sig),
            "n_overlap": found.n_overlap}
