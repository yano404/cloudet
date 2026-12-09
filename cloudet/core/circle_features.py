"""Circle features."""

from __future__ import annotations

import numpy as np
from cloudet.core.plane import Plane
from cloudet.core.circle_refinement import (
    Circle,
    CircleFitResult,
    RIM_FINISH_BAND_MM,
    RIM_SEED_BANDS_MM,
    _to_uv,
    plane_uv_basis,
    robust_fit_circle,
)


def rim_fit_from_seed(
    points: np.ndarray,
    plane: Plane,
    diameter_mm: float,
    seed_center: np.ndarray,
    *,
    threshold: float,
    bands_mm: tuple[float, ...] = RIM_SEED_BANDS_MM,
    ransac_iterations: int = 800,
    seed: int = 0,
) -> tuple[CircleFitResult, np.ndarray]:
    """Rim fit of a circle of known diameter starting near ``seed_center``.

    The same fit as on a hand-selected rim band (:func:`robust_fit_circle`
    on a locked ``plane``, fixed diameter), on the points whose in-plane
    distance from the current centre is within ``band`` of the radius; each
    band re-centres the next. On real stickers it reproduces hand rim fits
    when the seed is within ~2 mm of the centre; farther seeds may end on a
    different circle, so callers report how far the centre moved.

    Returns ``(result, selected)`` (``selected``: indices into ``points`` of
    the last band; ``result.inlier_mask`` is over them); raises ValueError
    (why) when a band holds fewer than 20 points or the finish does not
    settle.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = np.asarray(plane.normal, dtype=np.float64)
    R = 0.5 * float(diameter_mm)
    cur = np.asarray(seed_center, dtype=np.float64).reshape(3)
    cur = cur - plane.signed_distances(cur[None, :])[0] * n
    res = sel = None
    for band in bands_mm:
        d = np.linalg.norm(np.cross(pts - cur, n), axis=1)  # in-plane distance
        sel = np.flatnonzero(np.abs(d - R) <= float(band))
        if len(sel) < 20:
            raise ValueError(f"too few points ({len(sel)}) within {band:g} mm of the rim")
        res = robust_fit_circle(
            pts[sel], threshold=threshold, seed=seed, plane=plane,
            diameter_mm=diameter_mm, diameter_fixed=True, ransac_iterations=ransac_iterations,
        )
        cur = np.asarray(res.circle.center, dtype=np.float64)
    res, sel, _rounds = rim_fit_finish(pts, plane, diameter_mm, cur, threshold=threshold)
    return res, sel


def rim_fit_finish(
    points: np.ndarray,
    plane: Plane,
    diameter_mm: float,
    center: np.ndarray,
    *,
    threshold: float,
    band_mm: float = RIM_FINISH_BAND_MM,
    max_rounds: int = 20,
    tol_mm: float = 1e-4,
) -> tuple[CircleFitResult, np.ndarray, int]:
    """The finish of every rim fit: the circle of known diameter on the
    locked ``plane`` fitted to the points within ``band_mm`` of the radius
    about the current centre, re-centred until it moves less than
    ``tol_mm``. Started near the centre (Detect's, a hand selection's fit,
    the click bands') it gives one centre for one sticker; a narrow band also
    cannot slide across a dense flat face the way a wide one can.

    Each round refines the current circle (:func:`robust_fit_circle` with
    ``init``), with no random sampling: a RANSAC each round could pick
    another consensus when a few band points change and cycle between
    centres (22 of 215 circles in one survey, up to 1 mm apart) instead of
    settling, so the result was wherever the rounds ran out and measuring
    again moved it.

    Returns ``(result, selected, rounds)``; raises ValueError when the band
    holds fewer than 20 points or the centre has not settled after
    ``max_rounds``.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = np.asarray(plane.normal, dtype=np.float64)
    R = 0.5 * float(diameter_mm)
    cur = np.asarray(center, dtype=np.float64).reshape(3)
    cur = cur - plane.signed_distances(cur[None, :])[0] * n
    moved = float("inf")
    for rounds in range(1, max_rounds + 1):
        d = np.linalg.norm(np.cross(pts - cur, n), axis=1)
        sel = np.flatnonzero(np.abs(d - R) <= float(band_mm))
        if len(sel) < 20:
            raise ValueError(f"too few points ({len(sel)}) within {band_mm:g} mm of the rim")
        res = robust_fit_circle(
            pts[sel], threshold=threshold, plane=plane, diameter_mm=diameter_mm, diameter_fixed=True,
            init=Circle(cur, n, float(diameter_mm), True),
        )
        new = np.asarray(res.circle.center, dtype=np.float64)
        moved = float(np.linalg.norm(np.cross(new - cur, n)))
        cur = new
        if moved < tol_mm:
            return res, sel, rounds
    raise ValueError(f"the centre has not settled after {max_rounds} rounds (last move {moved * 1e3:.1f} um)")


FACE_RING = (1.3, 2.1)


DOT_RADIUS_MM = 3.0


def _fit_plane(p: np.ndarray, start_normal: np.ndarray, *, iterations: int = 5) -> tuple[np.ndarray, float, np.ndarray]:
    """Plane ``n · x = d`` through ``p`` with outliers beyond 3 MAD dropped.

    Starts from the median height along ``start_normal`` (robust to up to
    about half of the points off the face, e.g. a step through part of the
    ring), then refits least squares on the kept points; returns
    ``(n, d, kept mask)``.
    """

    def kept(res):
        med = float(np.median(res))
        mad = 1.4826 * float(np.median(np.abs(res - med)))
        return np.abs(res - med) <= max(3.0 * mad, 1e-6)

    keep = kept(p @ start_normal)
    if keep.sum() < 3:
        keep = np.ones(len(p), dtype=bool)
    for _ in range(iterations):
        c = p[keep].mean(axis=0)
        n = np.linalg.svd(p[keep] - c, full_matrices=False)[2][-1]
        new = kept((p - c) @ n)
        if new.sum() < 3 or np.array_equal(new, keep):
            break
        keep = new
    c = p[keep].mean(axis=0)
    n = np.linalg.svd(p[keep] - c, full_matrices=False)[2][-1]
    return n, float(n @ c), keep


def marker_dot(
    points: np.ndarray,
    circle: Circle,
    *,
    up: np.ndarray,
    ring: tuple[float, float] = FACE_RING,
    dot_radius_mm: float = DOT_RADIUS_MM,
    slab_mm: float = 2.0,
    min_ring: int = 20,
    min_dot: int = 5,
    n_bootstrap: int = 200,
    seed: int = 0,
) -> dict:
    """The point photogrammetry measures on a sticker: the top of its silver dot.

    ``circle`` is a fitted sticker (its in-plane centre is the dot's centre:
    dot and rim are taken as concentric), ``points`` the points around it
    (the group). Only points within ``slab_mm`` of the circle's plane count.

    * The **local face** is a plane fitted (from the median height, 3 MAD
      outliers dropped) to the
      ring ``ring × R`` around the sticker, not the group's plane: the face
      can be tilted against that at the sticker. ``normal`` is its normal,
      turned to the side of ``up``; ``ring_rms_mm`` (of the kept points) /
      ``ring_outlier_frac`` (share dropped: a step or another part nearby) /
      ``n_ring`` / ``ring_coverage`` (share of 12 sectors around the centre
      with points) describe the fit.
    * ``face_xyz``: the circle's centre carried along the circle's normal onto
      the local face.
    * ``height_mm`` (h_dot): median height above the local face, along
      ``normal``, of the points within ``dot_radius_mm`` of ``face_xyz``;
      ``n_dot`` of them, ``height_sigma_mm`` the bootstrap scatter of the
      median.

    The marker point is ``face_xyz + height_mm · normal``. What cannot be
    measured is ``None`` and never filled in; ``reason`` says why
    (``few_ring_points``: fewer than ``min_ring``; ``face_tilted``: the ring's
    plane more than 60° off the circle; ``few_dot_points``: fewer than
    ``min_dot`` dot points), ``None`` when all was measured.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cn = np.asarray(circle.normal, dtype=np.float64)
    c0 = np.asarray(circle.center, dtype=np.float64)
    R = circle.radius_mm
    out = {
        "face_xyz": None, "normal": None, "height_mm": None, "n_dot": 0, "height_sigma_mm": None,
        "n_ring": 0, "ring_rms_mm": None, "ring_coverage": 0.0, "ring_outlier_frac": None, "reason": None,
        "params": {"ring": [float(ring[0]), float(ring[1])], "dot_radius_mm": float(dot_radius_mm),
                   "slab_mm": float(slab_mm)},
    }
    h0 = (pts - c0) @ cn
    near = pts[np.abs(h0) <= slab_mm]
    u, v = plane_uv_basis(cn)
    xy = _to_uv(near, c0, u, v)
    r = np.linalg.norm(xy, axis=1)
    in_ring = (r >= ring[0] * R) & (r <= ring[1] * R)
    out["n_ring"] = int(in_ring.sum())
    if out["n_ring"] < min_ring:
        out["reason"] = "few_ring_points"
        return out
    sectors = np.floor((np.arctan2(xy[in_ring, 1], xy[in_ring, 0]) + np.pi) / (2 * np.pi) * 12).astype(int) % 12
    out["ring_coverage"] = len(np.unique(sectors)) / 12.0
    n, d, keep = _fit_plane(near[in_ring], cn)
    if float(n @ np.asarray(up, dtype=np.float64)) < 0:
        n, d = -n, -d
    if abs(float(n @ cn)) < 0.5:  # more than 60° off the circle: not the sticker's face
        out["reason"] = "face_tilted"
        return out
    res = near[in_ring][keep] @ n - d
    out["ring_rms_mm"] = float(np.sqrt(np.mean(res**2)))
    out["ring_outlier_frac"] = float(1.0 - keep.mean())
    face = c0 + (d - float(n @ c0)) / float(n @ cn) * cn
    out["face_xyz"] = [float(x) for x in face]
    out["normal"] = [float(x) for x in n]
    h = (pts - face) @ n
    radial = np.linalg.norm((pts - face) - h[:, None] * n, axis=1)
    dot = h[(np.abs(h) <= slab_mm) & (radial < dot_radius_mm)]
    out["n_dot"] = int(len(dot))
    if len(dot) < min_dot:
        out["reason"] = "few_dot_points"
        return out
    out["height_mm"] = float(np.median(dot))
    rng = np.random.default_rng(int(seed))
    meds = np.median(dot[rng.integers(0, len(dot), (int(n_bootstrap), len(dot)))], axis=1)
    out["height_sigma_mm"] = float(np.std(meds))
    return out


def scan_line_coverage(
    points: np.ndarray,
    order: np.ndarray,
    circle: Circle,
    *,
    radius_ratio: float = 1.5,
    slab_mm: float = 2.0,
    min_points: int = 50,
    min_run: int = 5,
    parallel_deg: float = 15.0,
) -> dict:
    """How densely scan lines cover a sticker, from the points' file order.

    ``order`` are the points' indices in the cloud file: a laser line probe
    writes a scan line as consecutive indices. Points within ``slab_mm`` of
    the circle's plane and ``radius_ratio × R`` of its centre are split into
    runs (consecutive indices, no jump over 5 point steps); the direction
    most runs share is the main pass.

    * ``line_step_mm``: median distance between consecutive points of a line;
    * ``line_spacing_mm``: median distance between neighbouring lines of the
      main pass, across them;
    * ``line_gap_mm``: the widest gap across the main pass direction between
      any points within R of the centre: where the position across the lines
      is not measured (sparse lines, or lines missing);
    * ``line_direction``: the main pass direction (unit, world), ``n_lines``.

    ``None`` values with fewer than ``min_points`` points or no runs.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    order = np.asarray(order, dtype=np.int64).reshape(-1)
    R = circle.radius_mm
    out = {"line_step_mm": None, "line_spacing_mm": None, "line_gap_mm": None, "line_direction": None,
           "n_lines": 0}
    u, v = plane_uv_basis(circle.normal)
    h = (pts - circle.center) @ circle.normal
    xy = _to_uv(pts, circle.center, u, v)
    sel = (np.abs(h) <= slab_mm) & (np.linalg.norm(xy, axis=1) < radius_ratio * R)
    if sel.sum() < min_points:
        return out
    o = np.argsort(order[sel], kind="stable")
    q, gi = xy[sel][o], order[sel][o]
    di = np.diff(gi)
    step = np.linalg.norm(np.diff(q, axis=0), axis=1)
    unit = int(di[di > 0].min()) if (di > 0).any() else 1
    along = di == unit
    if not along.any():
        return out
    med = float(np.median(step[along]))
    breaks = np.flatnonzero(~along | (step > 5.0 * med))
    runs = [q[r] for r in np.split(np.arange(len(q)), breaks + 1) if len(r) >= min_run]
    if not runs:
        return out
    dirs = np.array([np.linalg.svd(p - p.mean(axis=0), full_matrices=False)[2][0] for p in runs])
    cos = np.cos(np.radians(parallel_deg))
    counts = [(np.abs(dirs @ d0) > cos).sum() for d0 in dirs]
    main = np.abs(dirs @ dirs[int(np.argmax(counts))]) > cos
    # the pass direction: the length-weighted mean of its runs (one short run's is noisy)
    ref = dirs[int(np.argmax(counts))]
    D = sum(np.sign(d @ ref) * d * len(p) for d, p, m in zip(dirs, runs, main) if m)
    D = D / np.linalg.norm(D)
    P = np.array([-D[1], D[0]])
    pos = np.sort([float(np.median(p @ P)) for p, m in zip(runs, main) if m])
    gaps = np.diff(pos)
    gaps = gaps[gaps > 0.5 * med]                       # pieces of one line are not two lines
    out["line_step_mm"] = med
    out["line_spacing_mm"] = float(np.median(gaps)) if len(gaps) else None
    a, b = q @ D, q @ P
    inner = np.sort(b[(np.abs(a) < R) & (np.abs(b) < R)])
    out["line_gap_mm"] = float(np.max(np.diff(inner))) if len(inner) >= 2 else None
    out["line_direction"] = [float(x) for x in (D[0] * u + D[1] * v)]
    out["n_lines"] = int(main.sum())
    return out
