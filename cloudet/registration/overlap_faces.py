"""The points an ICP overlap rests on and their faces (layout design R3, R4, 12-02): which points the ICP used, grouped
into the faces they lie on; an overlap is written by those faces ("1 face (n ≈ +x): holds its normal").

The ICP's points are found again from its result, not stored: the source's thinned points placed by the overlap's
ICP transform, each with its nearest target point within ``overlap_mm`` (a correspondence) and kept when its
point-to-plane distance is within the Tukey width (0.2 mm), the target's normals estimated within 5 mm — the last
step of :func:`cloudet.registration.icp.pair_icp`. On the survey copy it gives the very counts and RMS the edge
cache holds (8–11: 57573 correspondences, 40601 inliers, 81 µm).

Their faces (newgui_4 part 7): 10 mm cells of those points; in each, a plane fitted on each scan's points of the
cell alone, both planar (RMS ≤ 0.3 mm, at least 10 points) and facing the same way (10°); the cells grouped by
normal (10°) and plane (20 mm). (A plane fitted on a cell and its 26 neighbours — 3 cells wide — mixes the faces
at every edge and step: at 20 mm almost no cell of these overlaps passed.) A face's share is of the ICP's points.
Read from the ICP's thinned clouds, only when they are cached (nothing is written here). The directions come from
the overlap's information as the adjustment weighs it (δ included, the overlaps' weight scale applied), the
rotation marginalised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.registration.overlap import voxel_key

__all__ = ["FacesFound", "OverlapFace", "cached_thinned_cloud", "cell_planes", "directions", "icp_points",
           "overlap_faces"]

FACE_DEG = 10.0
FACE_MM = 20.0
CELL_MM = 10.0
PLANAR_RMS_MM = 0.3
MIN_CELL_POINTS = 10
TUKEY_MM = 0.2  # pair_icp's robust_k_mm
NORMAL_RADIUS_MM = 5.0  # pair_icp's normal_radius_mm
MIN_SHARE = 0.02  # a face holding less of the ICP's points than this is not named
NULL_REL = 1e-12  # information below this share of the largest: a direction not held at all (1σ ∞)


@dataclass(frozen=True)
class OverlapFace:
    normal: tuple  # unit, the target's exported frame
    n_points: int
    centroid: tuple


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
    from cloudet.registration._jsonio import read_json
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
        if not same_cloud(read_json(meta), fp, root, scan):
            return None, f"{scan.id}'s thinned cloud is of another cloud (Compute overlaps makes it again)"
        return np.load(npy), ""
    except Exception as e:  # noqa: BLE001 - an explanation only: said, never stops the Pre-check
        return None, f"{scan.id}'s thinned cloud cannot be read ({type(e).__name__}: {e})"


def icp_points(src_xyz, tgt_xyz, icp_transform, *, overlap_mm: float = 3.0, robust_k_mm: float = TUKEY_MM,
               normal_radius_mm: float = NORMAL_RADIUS_MM):
    """The ICP's last step again: (inliers' source points placed in the target's frame, their target normals,
    their point-to-plane residuals, how many correspondences)."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    A = np.asarray(tgt_xyz, float)
    T = np.asarray(icp_transform, float)
    B = np.asarray(src_xyz, float) @ T[:3, :3].T + T[:3, 3]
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
                  max_deg: float = FACE_DEG, max_mm: float = FACE_MM) -> FacesFound:
    """The ICP's points of the overlap (the target's frame) and their faces, most points first."""
    pts, _n, r, n_corr = icp_points(src_xyz, tgt_xyz, icp_transform, overlap_mm=overlap_mm)
    labels = np.full(len(pts), -1, int)
    rms = float(np.sqrt(np.mean(r ** 2))) * 1e3 if len(r) else None
    if not len(pts):
        return FacesFound([], 0, pts, labels, n_corr, rms)
    T = np.asarray(icp_transform, float)
    A = np.asarray(tgt_xyz, float)
    B = np.asarray(src_xyz, float) @ T[:3, :3].T + T[:3, 3]
    kp = voxel_key(np.floor(pts / cell_mm).astype(np.int64))
    cells, inv, cnt = np.unique(kp, return_inverse=True, return_counts=True)
    planar, normals, centres = [], [], []
    cos = np.cos(np.radians(max_deg))
    fits = []
    for P in (A, B):  # each scan's own points of the cells (only those near the ICP's points)
        kk = voxel_key(np.floor(P / cell_mm).astype(np.int64))
        sel = np.isin(kk, cells)
        fits.append(cell_planes(P[sel], cell_mm) if sel.any() else None)
    for k in cells:
        ok, nrm, ctr = False, None, None
        if fits[0] is not None and fits[1] is not None:
            ia, ib = np.searchsorted(fits[0][0], k), np.searchsorted(fits[1][0], k)
            if ia < len(fits[0][0]) and fits[0][0][ia] == k and ib < len(fits[1][0]) and fits[1][0][ib] == k:
                na, nb = fits[0][2][ia], fits[1][2][ib]
                ok = (fits[0][3][ia] <= PLANAR_RMS_MM and fits[1][3][ib] <= PLANAR_RMS_MM
                      and fits[0][4][ia] >= MIN_CELL_POINTS and fits[1][4][ib] >= MIN_CELL_POINTS
                      and abs(float(na @ nb)) >= cos)
                nrm, ctr = na, fits[0][1][ia]
        planar.append(ok)
        normals.append(nrm)
        centres.append(ctr)
    groups: list[dict] = []
    cell_face = np.full(len(cells), -1, int)
    for i in np.argsort(-cnt):
        if not planar[i]:
            continue
        n_v, x = normals[i], centres[i]
        for gi, g in enumerate(groups):
            if abs(float(n_v @ g["n0"])) >= cos and abs(float((x - g["x0"]) @ g["n0"])) <= max_mm:
                s = 1.0 if float(n_v @ g["n0"]) >= 0 else -1.0
                g["sn"] += s * cnt[i] * n_v
                g["sx"] += cnt[i] * x
                g["n"] += int(cnt[i])
                cell_face[i] = gi
                break
        else:
            cell_face[i] = len(groups)
            groups.append({"n0": n_v, "x0": x, "sn": cnt[i] * n_v, "sx": cnt[i] * x, "n": int(cnt[i])})
    order = sorted(range(len(groups)), key=lambda gi: -groups[gi]["n"])
    rank = {gi: k for k, gi in enumerate(order)}
    faces = [OverlapFace(tuple(groups[gi]["sn"] / np.linalg.norm(groups[gi]["sn"])), groups[gi]["n"],
                         tuple(groups[gi]["sx"] / groups[gi]["n"])) for gi in order]
    cf = np.array([rank.get(f, -1) if f >= 0 else -1 for f in cell_face], int)
    labels = cf[inv]
    return FacesFound(faces, len(pts), pts, labels, n_corr, rms)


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


def directions(information, weight_scale: float, found, *, to_world=None) -> dict:
    """What an overlap holds and where it is weakest, by its faces. ``found``: :class:`FacesFound` (or a list of
    faces: their points are then the whole). Returns {"faces": [(label, normal hint, share of the overlap's
    points)], "holds": [(labels, 1σ µm along their normal)] (parallel faces together: one direction),
    "weakest": (text, 1σ µm), "sigmas_um": (3 principal 1σ, smallest first; ∞ for a direction not held)}.
    ``to_world``: a rotation to write the normals' hint in (the registered frame); the target's frame otherwise."""
    if not isinstance(found, FacesFound):
        found = FacesFound(list(found), sum(f.n_points for f in found))
    lam, vec = np.linalg.eigh(_t_information(information, weight_scale))
    held = lam > NULL_REL * max(float(lam.max()), 0.0)
    sig = sorted(float(np.sqrt(1.0 / x)) * 1e3 if h else float("inf") for x, h in zip(lam, held))
    weak = vec[:, int(np.argmin(lam))]  # the least information: the weakest (a null direction first)
    weak_sig = sig[-1]
    total = max(found.n_overlap, 1)
    named = [f for f in found.faces if f.n_points / total >= MIN_SHARE][:3]
    R = np.eye(3) if to_world is None else np.asarray(to_world, float)[:3, :3]
    labels = "ABC"
    face_rows = [(f"face {labels[k]}", _axis_hint(R @ np.asarray(f.normal)), f.n_points / total)
                 for k, f in enumerate(named)]
    # the directions held: one per set of parallel faces (two parallel walls hold one direction)
    cos = np.cos(np.radians(FACE_DEG))
    sets: list[list[int]] = []
    for k, f in enumerate(named):
        for st in sets:
            if abs(float(np.asarray(named[st[0]].normal) @ np.asarray(f.normal))) >= cos:
                st.append(k)
                break
        else:
            sets.append([k])
    holds = [(_set_name(st, labels), _sigma_along(named[st[0]].normal, lam, vec))
             for st in sets]
    if not named:
        text = f"along ≈ {_axis_hint(R @ weak).replace('n ≈ ', '')} of the registered frame"
    else:
        ns = [np.asarray(named[st[0]].normal) for st in sets]
        names = [_set_name(st, labels) for st in sets]
        dots = [abs(float(weak @ n)) for n in ns]
        k = int(np.argmax(dots))
        if dots[k] > 0.9:
            text = f"near the normal of {names[k]}"
        elif len(ns) >= 2 and np.linalg.norm(np.cross(ns[0], ns[1])) > 0.3 and \
                abs(float(weak @ np.cross(ns[0], ns[1]) / np.linalg.norm(np.cross(ns[0], ns[1])))) > 0.9:
            text = f"along the line where {names[0]} and {names[1]} meet"
        elif all(d < 0.3 for d in dots):
            text = f"along {names[0]}" if len(ns) == 1 else "along all the faces"
        elif len(ns) == 1:
            text = f"{_deg(dots[0]):.0f}° from the normal of {names[0]}"
        else:
            text = "across the faces (" + ", ".join(f"{_deg(d):.0f}° from the normal of {nm}"
                                                    for d, nm in zip(dots, names)) + ")"
    return {"faces": face_rows, "holds": holds, "weakest": (text, weak_sig), "sigmas_um": tuple(sig),
            "n_overlap": found.n_overlap}
