"""The faces an ICP overlap rests on, and which translation directions they hold (layout design R4, 12-02): an overlap
is written by the faces the two scans share ("holds: the normal of face A · weakest: along face A"), not by the
scan's axes.

The faces are found as R3 finds them: A's local planes (``local_mm`` voxels), the source's points placed by the
overlap's own ICP transform that lie on a planar patch of A facing the same way within ``overlap_mm``; those voxels
grouped by their normals (``max_deg``) and planes (``max_mm``). Read from the ICP's thinned clouds, only when they
are cached (nothing is written here). The directions come from the overlap's information as the adjustment weighs
it (δ included, the overlaps' weight scale applied), the rotation marginalised.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cloudet.registration.overlap import local_planes, voxel_key

__all__ = ["FacesFound", "OverlapFace", "cached_thinned_cloud", "directions", "overlap_faces"]

FACE_DEG = 10.0
FACE_MM = 20.0
LOCAL_MM = 10.0  # finer than R3's 20 mm maps: at 20 mm most of the survey overlaps have no planar patch (newgui_3)
MIN_SHARE = 0.02  # a face holding less of the overlap's points than this is not named
NULL_REL = 1e-12  # information below this share of the largest: a direction not held at all (1σ ∞)


@dataclass(frozen=True)
class OverlapFace:
    normal: tuple  # unit, the target's exported frame
    n_points: int
    centroid: tuple


@dataclass(frozen=True)
class FacesFound:
    faces: list  # OverlapFace, most points first
    n_overlap: int  # the overlap's points (the source's points within overlap_mm of the target's surface)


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


def overlap_faces(src_xyz, tgt_xyz, icp_transform, *, overlap_mm: float = 3.0, local_mm: float = LOCAL_MM,
                  max_deg: float = FACE_DEG, max_mm: float = FACE_MM) -> FacesFound:
    """The faces of the overlap (the target's frame), most points first, and the overlap's points in all."""
    A = np.asarray(tgt_xyz, float)
    T = np.asarray(icp_transform, float)
    B = np.asarray(src_xyz, float) @ T[:3, :3].T + T[:3, 3]
    if len(A) == 0 or len(B) == 0:
        return FacesFound([], 0)
    keys, c, normal, planar = local_planes(A, local_mm, 10, 0.3)
    keys_b, _cb, normal_b, planar_b = local_planes(B, local_mm, 10, 0.3)
    kb = voxel_key(np.floor(B / local_mm).astype(np.int64))
    pos = np.clip(np.searchsorted(keys, kb), 0, len(keys) - 1)
    pos_b = np.searchsorted(keys_b, kb)
    near = (keys[pos] == kb) & (np.abs(np.einsum("ij,ij->i", B - c[pos], normal[pos])) <= overlap_mm)
    n_overlap = int(near.sum())  # every point of the overlap, planar or not: what a face's share is of
    same = np.abs(np.einsum("ij,ij->i", normal[pos], normal_b[pos_b])) >= np.cos(np.radians(max_deg))
    pos = pos[near & planar[pos] & planar_b[pos_b] & same]
    if not len(pos):
        return FacesFound([], n_overlap)
    vox, counts = np.unique(pos, return_counts=True)
    cos = np.cos(np.radians(max_deg))
    groups: list[dict] = []
    for i in np.argsort(-counts):
        n_v, x = normal[vox[i]], c[vox[i]]
        for g in groups:
            if abs(float(n_v @ g["n0"])) >= cos and abs(float((x - g["x0"]) @ g["n0"])) <= max_mm:
                s = 1.0 if float(n_v @ g["n0"]) >= 0 else -1.0
                g["sn"] += s * counts[i] * n_v
                g["sx"] += counts[i] * x
                g["n"] += int(counts[i])
                break
        else:
            groups.append({"n0": n_v, "x0": x, "sn": counts[i] * n_v, "sx": counts[i] * x, "n": int(counts[i])})
    out = [OverlapFace(tuple(g["sn"] / np.linalg.norm(g["sn"])), g["n"], tuple(g["sx"] / g["n"])) for g in groups]
    return FacesFound(sorted(out, key=lambda f: -f.n_points), n_overlap)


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
    holds = [(" and ".join(f"face {labels[k]}" for k in st), _sigma_along(named[st[0]].normal, lam, vec))
             for st in sets]
    if not named:
        text = f"along ≈ {_axis_hint(R @ weak).replace('n ≈ ', '')} of the registered frame"
    else:
        ns = [np.asarray(named[st[0]].normal) for st in sets]
        names = [" and ".join(f"face {labels[k]}" for k in st) for st in sets]
        dots = [abs(float(weak @ n)) for n in ns]
        k = int(np.argmax(dots))
        if dots[k] > 0.9:
            text = f"near the normal of {names[k]}"
        elif len(ns) >= 2 and np.linalg.norm(np.cross(ns[0], ns[1])) > 0.3 and \
                abs(float(weak @ np.cross(ns[0], ns[1]) / np.linalg.norm(np.cross(ns[0], ns[1])))) > 0.9:
            text = f"along the line where {names[0]} meets {names[1]}"
        elif all(d < 0.3 for d in dots):
            text = f"along {names[0]}" if len(ns) == 1 else "along all the faces"
        elif len(ns) == 1:
            text = f"{_deg(dots[0]):.0f}° from the normal of {names[0]}"
        else:
            text = "across the faces (" + ", ".join(f"{_deg(d):.0f}° from the normal of {nm}"
                                                    for d, nm in zip(dots, names)) + ")"
    return {"faces": face_rows, "holds": holds, "weakest": (text, weak_sig), "sigmas_um": tuple(sig),
            "n_overlap": found.n_overlap}
