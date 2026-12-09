"""Photo similarity."""

from __future__ import annotations

import numpy as np
from cloudet.data.photogrammetry import Similarity


def fit_similarity(src: np.ndarray, dst: np.ndarray, *, fixed_scale: bool = False) -> Similarity:
    """Least-squares ``dst ≈ s R src + t`` (Umeyama); ``fixed_scale``: s = 1."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 3)
    if len(src) < 3:
        raise ValueError("a similarity needs at least 3 point pairs")
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - ms, dst - md
    spread = np.linalg.svd(a, compute_uv=False)
    if spread[0] <= 0 or spread[1] < 1e-3 * spread[0]:
        raise ValueError("the points are (nearly) in a line: their rotation is not determined")
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    var = float(np.sum(a * a))
    s = 1.0 if fixed_scale or var <= 0 else float(np.sum(S * np.diag(D)) / var)
    return Similarity(R, md - s * R @ ms, s)
