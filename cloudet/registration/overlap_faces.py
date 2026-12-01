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

__all__ = ["OverlapFace", "cached_thinned_cloud", "directions", "overlap_faces"]

FACE_DEG = 10.0
FACE_MM = 20.0
LOCAL_MM = 20.0
MIN_SHARE = 0.05  # a face with fewer of the overlap's points than this share is not named


@dataclass(frozen=True)
class OverlapFace:
    normal: tuple  # unit, the target's exported frame
    n_points: int
    centroid: tuple


def cached_thinned_cloud(root: str | Path, scan, voxel_mm: float) -> np.ndarray | None:
    """The ICP's thinned cloud of ``scan`` when its cache is there and is of the cloud now; None otherwise (it is
    not made here)."""
    from cloudet.registration._jsonio import read_json
    from cloudet.registration.edge_cache import same_cloud, scan_cloud_identity

    root = Path(root)
    cache = root / "scans" / scan.id / "cache"
    npy, meta = cache / f"register_v{voxel_mm:g}.npy", cache / f"register_v{voxel_mm:g}.json"
    if not (npy.is_file() and meta.is_file()):
        return None
    try:
        if same_cloud(read_json(meta), scan_cloud_identity(root, scan), root, scan):
            return np.load(npy)
    except (OSError, ValueError):
        return None
    return None


def overlap_faces(src_xyz, tgt_xyz, icp_transform, *, overlap_mm: float = 3.0, local_mm: float = LOCAL_MM,
                  max_deg: float = FACE_DEG, max_mm: float = FACE_MM) -> list[OverlapFace]:
    """The faces of the overlap (the target's frame), most points first."""
    A = np.asarray(tgt_xyz, float)
    T = np.asarray(icp_transform, float)
    B = np.asarray(src_xyz, float) @ T[:3, :3].T + T[:3, 3]
    keys, c, normal, planar = local_planes(A, local_mm, 10, 0.3)
    keys_b, _cb, normal_b, planar_b = local_planes(B, local_mm, 10, 0.3)
    kb = voxel_key(np.floor(B / local_mm).astype(np.int64))
    pos = np.clip(np.searchsorted(keys, kb), 0, len(keys) - 1)
    pos_b = np.searchsorted(keys_b, kb)
    same = np.abs(np.einsum("ij,ij->i", normal[pos], normal_b[pos_b])) >= np.cos(np.radians(max_deg))
    ok = (keys[pos] == kb) & planar[pos] & planar_b[pos_b] & same
    pos, q = pos[ok], B[ok]
    d = np.einsum("ij,ij->i", q - c[pos], normal[pos])
    pos = pos[np.abs(d) <= overlap_mm]
    if not len(pos):
        return []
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
    return sorted(out, key=lambda f: -f.n_points)


def _t_covariance(information: np.ndarray, weight_scale: float) -> np.ndarray:
    H = np.asarray(information, float) * weight_scale
    Hrr, Hrt, Htt = H[:3, :3], H[:3, 3:], H[3:, 3:]
    return np.linalg.pinv(Htt - Hrt.T @ np.linalg.pinv(Hrr) @ Hrt)


def _axis_hint(n) -> str:
    n = np.asarray(n, float)
    i = int(np.argmax(np.abs(n)))
    return f"n ≈ {'+' if n[i] >= 0 else '-'}{'xyz'[i]}" + ("" if abs(n[i]) > 0.9 else f" ({abs(n[i]):.2f})")


def directions(information, weight_scale: float, faces: list[OverlapFace], *, to_world=None) -> dict:
    """What an overlap holds and where it is weakest, by its faces: {"faces": [(label, n hint, points share)],
    "holds": [(label, 1σ µm along its normal)], "weakest": (text, 1σ µm), "sigmas_um": (3 principal 1σ)}.
    ``to_world``: a rotation to write the normals' hint in (the registered frame); the target's frame otherwise."""
    S = _t_covariance(information, weight_scale)
    w, v = np.linalg.eigh(S)
    sig = tuple(float(np.sqrt(max(x, 0.0))) * 1e3 for x in w)
    total = sum(f.n_points for f in faces) or 1
    named = [f for f in faces if f.n_points / total >= MIN_SHARE][:3]
    R = np.eye(3) if to_world is None else np.asarray(to_world, float)[:3, :3]
    labels = "ABC"
    face_rows = [(f"face {labels[k]}", _axis_hint(R @ np.asarray(f.normal)), f.n_points / total)
                 for k, f in enumerate(named)]
    holds = [(f"face {labels[k]}", float(np.sqrt(np.asarray(f.normal) @ S @ np.asarray(f.normal))) * 1e3)
             for k, f in enumerate(named)]
    weak = v[:, -1]
    if not named:
        text = f"along ≈ {_axis_hint(R @ weak).replace('n ≈ ', '')} of the registered frame"
    else:
        ns = [np.asarray(f.normal) for f in named]
        dots = [abs(float(weak @ n)) for n in ns]
        if len(ns) >= 2:
            line = np.cross(ns[0], ns[1])
            if np.linalg.norm(line) > 0.3 and abs(float(weak @ line / np.linalg.norm(line))) > 0.9:
                text = "along the line where face A meets face B"
            elif dots[0] < 0.3:
                text = "along face A"
            else:
                k = int(np.argmax(dots))
                text = f"near the normal of face {labels[k]}" if dots[k] > 0.9 else \
                    f"across the faces ({', '.join(f'{np.degrees(np.arccos(min(d, 1.0))):.0f}° from face {labels[i]} normal' for i, d in enumerate(dots))})"
        else:
            text = "along face A" if dots[0] < 0.3 else \
                ("near the normal of face A" if dots[0] > 0.9 else
                 f"{np.degrees(np.arccos(min(dots[0], 1.0))):.0f}° from the normal of face A")
    return {"faces": face_rows, "holds": holds, "weakest": (text, sig[-1]), "sigmas_um": sig}
