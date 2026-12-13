"""Fit local planes to the points of adjacent voxels."""

import numpy as np


_NEIGHBOURS = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij")).reshape(3, -1).T


def voxel_key(ijk: np.ndarray) -> np.ndarray:
    return (ijk[..., 0] * 1_000_003 + ijk[..., 1]) * 1_000_003 + ijk[..., 2]


def local_planes(pts: np.ndarray, local_mm: float, min_points: int, max_rms_mm: float):
    """A's local planes: per ``local_mm`` voxel, the plane of the points of it and its 26 neighbours
    (moment sums; a surface on a voxel's face is not cut in two). Returns the voxels' sorted keys,
    their centroids, normals (Plane's sign convention) and whether they are planar (enough points,
    rms about the plane ≤ ``max_rms_mm``)."""
    ijk = np.floor(pts / local_mm).astype(np.int64)
    key = voxel_key(ijk)
    keys, first, inv = np.unique(key, return_index=True, return_inverse=True)
    V = len(keys)
    n0 = np.bincount(inv, minlength=V).astype(np.float64)
    s1 = np.stack([np.bincount(inv, pts[:, k], minlength=V) for k in range(3)], axis=1)
    s2 = np.zeros((V, 3, 3))
    for a_ in range(3):
        for b_ in range(a_, 3):
            s2[:, a_, b_] = s2[:, b_, a_] = np.bincount(inv, pts[:, a_] * pts[:, b_], minlength=V)
    vijk = ijk[first]  # each voxel's index
    N0, S1, S2 = np.zeros(V), np.zeros((V, 3)), np.zeros((V, 3, 3))
    for off in _NEIGHBOURS:
        k = voxel_key(vijk + off)
        pos = np.clip(np.searchsorted(keys, k), 0, V - 1)
        hit = keys[pos] == k
        N0[hit] += n0[pos[hit]]
        S1[hit] += s1[pos[hit]]
        S2[hit] += s2[pos[hit]]
    c = S1 / N0[:, None]
    cov = S2 / N0[:, None, None] - c[:, :, None] * c[:, None, :]
    w, vec = np.linalg.eigh(cov)
    normal = vec[:, :, 0]
    big = np.argmax(np.abs(normal), axis=1)
    normal *= np.sign(normal[np.arange(V), big])[:, None]
    planar = (N0 >= min_points) & (np.sqrt(np.clip(w[:, 0], 0, None)) <= max_rms_mm)
    return keys, c, normal, planar
