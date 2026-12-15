"""Fit and propose similarities between photo points and registered stickers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from cloudet.data.constants import PHOTO_MATCH_MM
from cloudet.data.photo_matches import Similarity


@dataclass(frozen=True)
class PhotoMatchOptions:
    """Choose the search, scale and distance limits for photogrammetry pairing."""

    tolerance_mm: float = PHOTO_MATCH_MM
    sigma_mm: float = 0.3
    fixed_scale: bool = False
    neighbours: int = 7
    max_hypotheses: int = 4000
    seed: int = 0
    near_mm: float | None = None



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


def _ordered_triangles(points, neighbours):
    """List nearby triangles with vertices ordered by their opposite side lengths."""
    if len(points) < 3:
        return np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3))
    _, nearest = cKDTree(points).query(points, k=min(neighbours + 1, len(points)))
    triples = set()
    for centre, row in enumerate(nearest):
        around = [int(index) for index in row[1:]]
        for i in range(len(around)):
            for j in range(i + 1, len(around)):
                triples.add(tuple(sorted((centre, around[i], around[j]))))
    triangles = np.array(sorted(triples), dtype=np.int64).reshape(-1, 3)
    opposite = np.stack([
        np.linalg.norm(points[triangles[:, 1]] - points[triangles[:, 2]], axis=1),
        np.linalg.norm(points[triangles[:, 0]] - points[triangles[:, 2]], axis=1),
        np.linalg.norm(points[triangles[:, 0]] - points[triangles[:, 1]], axis=1),
    ], axis=1)
    order = np.argsort(opposite, axis=1)
    return np.take_along_axis(triangles, order, axis=1), np.take_along_axis(opposite, order, axis=1)


def _usable_sides(lengths, scale_tolerance):
    longest = lengths[:, 2]
    return ((lengths[:, 0] / longest > 0.25) & ((lengths[:, 1] - lengths[:, 0]) > 2 * scale_tolerance)
            & ((lengths[:, 2] - lengths[:, 1]) > 2 * scale_tolerance))


def similarity_hypotheses(stickers, photos, options: PhotoMatchOptions):
    """Propose photo-to-sticker transforms from triangles with compatible sides."""
    side_tolerance = float(np.sqrt(2.0) * options.sigma_mm)
    sticker_triangles, sticker_lengths = _ordered_triangles(stickers, options.neighbours)
    photo_triangles, photo_lengths = _ordered_triangles(photos, options.neighbours)
    if not len(sticker_triangles) or not len(photo_triangles):
        return []
    sticker_mask = _usable_sides(sticker_lengths, side_tolerance)
    # The units of photo lengths may differ until the scale is known.
    relative_tolerance = side_tolerance / np.median(sticker_lengths[:, 2])
    photo_mask = _usable_sides(photo_lengths, relative_tolerance * np.median(photo_lengths[:, 2]))
    sticker_triangles, sticker_lengths = sticker_triangles[sticker_mask], sticker_lengths[sticker_mask]
    photo_triangles, photo_lengths = photo_triangles[photo_mask], photo_lengths[photo_mask]
    if not len(sticker_triangles) or not len(photo_triangles):
        return []
    sticker_ratios = sticker_lengths[:, :2] / sticker_lengths[:, 2:]
    photo_ratios = photo_lengths[:, :2] / photo_lengths[:, 2:]
    radius = 3.0 * side_tolerance / sticker_lengths[:, 2]
    tree = cKDTree(photo_ratios)
    candidates = []
    for i, indices in enumerate(tree.query_ball_point(sticker_ratios, radius)):
        for j in indices:
            if options.fixed_scale and abs(sticker_lengths[i, 2] - photo_lengths[j, 2]) > 3.0 * side_tolerance:
                continue
            candidates.append((i, j))
    rng = np.random.default_rng(options.seed)
    if len(candidates) > options.max_hypotheses:
        selected = rng.choice(len(candidates), options.max_hypotheses, replace=False)
        candidates = [candidates[index] for index in selected]
    hypotheses = []
    for i, j in candidates:
        photo_points = photos[photo_triangles[j]]
        sticker_points = stickers[sticker_triangles[i]]
        try:
            transform = fit_similarity(photo_points, sticker_points, fixed_scale=options.fixed_scale)
        except ValueError:  # A flat triangle fixes no rotation.
            continue
        if transform.scale > 0 and np.all(
            np.linalg.norm(transform.apply(photo_points) - sticker_points, axis=1) < 3.0 * side_tolerance
        ):
            hypotheses.append(transform)
    return hypotheses
