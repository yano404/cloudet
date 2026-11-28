"""Planar circle fitting (project to plane UV, then 2D RANSAC / LSQ).

Circle model: center ``c``, plane unit normal ``n``, diameter ``Φ`` (mm).
Residual is the distance in the plane from ``c`` to the projected point,
minus ``Φ/2`` (plus a small out-of-plane penalty when scoring 3D points).

When a supporting ``plane`` is given (UV / Groups face), it is **locked**:
only the in-plane center (and free diameter) are estimated, so the center
lies on that face by construction. If omitted, a plane is estimated once
from the points and then locked the same way.

API / JSON use **diameter_mm**. With ``diameter_fixed``, only the center
is estimated on the locked plane.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cloudet.core.cylinder import circle_from_three_points
from cloudet.core.plane import Plane, fit_plane_lsq, mad_sigma, residual_stats, robust_fit_plane

__all__ = [
    "Circle",
    "CircleFitResult",
    "fit_circle_2d_lsq",
    "marker_circle_stats",
    "marker_dot",
    "scan_line_coverage",
    "ransac_circle",
    "robust_fit_circle",
    "rim_fit_from_seed",
    "sticker_height",
]


def _sample_indices(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    size = int(min(size, n))
    if size <= 0:
        return np.empty(0, dtype=np.int64)
    if size >= n:
        return np.arange(n, dtype=np.int64)
    return rng.choice(n, size=size, replace=False).astype(np.int64, copy=False)


def plane_uv_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    n = n / np.linalg.norm(n)
    tmp = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, tmp)
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


def _to_uv(points: np.ndarray, origin: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = np.asarray(points, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    return np.column_stack([w @ u, w @ v])


def fit_circle_2d_lsq(
    xy: np.ndarray,
    *,
    diameter_mm: float | None = None,
    diameter_fixed: bool = False,
) -> tuple[np.ndarray, float]:
    """Algebraic 2D circle fit. Returns ``(center_xy, radius)``."""
    pts = np.asarray(xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("xy must have shape (N, 2)")
    if len(pts) < 3:
        raise ValueError("need at least 3 points")

    if diameter_fixed:
        if diameter_mm is None or float(diameter_mm) <= 0:
            raise ValueError("diameter_fixed requires diameter_mm > 0")
        r = 0.5 * float(diameter_mm)
        # Minimize sum (||x-c||^2 - r^2)^2 ≈ geometric; use centroid of
        # points scaled toward circle: geometric center ≈ mean for uniform arc.
        # Better: solve for center with fixed r via iterative update.
        c = pts.mean(axis=0)
        for _ in range(20):
            d = pts - c
            dist = np.linalg.norm(d, axis=1)
            # Avoid zero
            dist = np.maximum(dist, 1e-12)
            # Move center so mean radial error is zero.
            c = c + np.mean(((dist - r) / dist)[:, None] * d, axis=0)
        return c, r

    # Kåsa / algebraic fit: x^2+y^2 + D x + E y + F = 0
    x = pts[:, 0]
    y = pts[:, 1]
    A = np.column_stack([x, y, np.ones(len(pts))])
    b = -(x * x + y * y)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError as e:
        raise ValueError("degenerate circle fit") from e
    d, e, f = sol
    cx = -0.5 * d
    cy = -0.5 * e
    r2 = cx * cx + cy * cy - f
    if not np.isfinite(r2) or r2 <= 0:
        raise ValueError("degenerate circle fit")
    return np.array([cx, cy], dtype=np.float64), float(np.sqrt(r2))


@dataclass(frozen=True)
class Circle:
    """Circle in 3D: center, plane normal, diameter (mm)."""

    center: np.ndarray
    normal: np.ndarray
    diameter_mm: float
    diameter_fixed: bool = False

    def __post_init__(self):
        c = np.asarray(self.center, dtype=np.float64).reshape(3)
        n = np.asarray(self.normal, dtype=np.float64).reshape(3)
        nn = np.linalg.norm(n)
        if not np.isfinite(nn) or nn == 0.0:
            raise ValueError("circle normal must be finite and non-zero")
        n = n / nn
        k = int(np.argmax(np.abs(n)))
        if n[k] < 0:
            n = -n
        diam = float(self.diameter_mm)
        if not np.isfinite(diam) or diam <= 0.0:
            raise ValueError("diameter_mm must be finite and > 0")
        object.__setattr__(self, "center", c)
        object.__setattr__(self, "normal", n)
        object.__setattr__(self, "diameter_mm", diam)
        object.__setattr__(self, "diameter_fixed", bool(self.diameter_fixed))

    @property
    def radius_mm(self) -> float:
        return 0.5 * self.diameter_mm

    @property
    def plane(self) -> Plane:
        return Plane(self.normal, float(-self.normal @ self.center))

    def residuals(self, points: np.ndarray) -> np.ndarray:
        """In-plane radial residual (ignores out-of-plane for the signed value)."""
        pts = np.asarray(points, dtype=np.float64)
        u, v = plane_uv_basis(self.normal)
        xy = _to_uv(pts, self.center, u, v)
        return np.linalg.norm(xy, axis=1) - self.radius_mm

    def distances(self, points: np.ndarray) -> np.ndarray:
        return np.abs(self.residuals(points))


@dataclass
class CircleFitResult:
    circle: Circle
    inlier_mask: np.ndarray
    n_iterations: int
    converged: bool
    threshold: float
    stats_inliers: dict
    stats_all: dict
    status: str = "ok"
    reasons: list[str] | None = None

    def __post_init__(self):
        if self.reasons is None:
            self.reasons = []

    @property
    def n_inliers(self) -> int:
        return int(np.count_nonzero(self.inlier_mask))


def marker_circle_stats(
    points: np.ndarray,
    circle: Circle,
    inlier_mask: np.ndarray,
    *,
    n_bootstrap: int = 50,
    seed: int = 0,
    inside_frac: float = 0.7,
    ring: tuple[float, float] = (1.1, 1.5),
    min_points: int = 5,
    height_points: np.ndarray | None = None,
    slab_mm: float = 2.0,
) -> dict:
    """Center scatter and sticker height of a fitted marker circle.

    ``points`` are the points the circle was fitted on (the selection),
    ``inlier_mask`` its rim inliers. The height uses ``height_points``
    (e.g. the whole plane group: a rim selection usually holds neither the
    inside nor the outer ring) or ``points`` when omitted; only points within
    ``slab_mm`` of the circle's plane count, so other structure nearby does not.

    * ``center_sigma_mm``: bootstrap of the rim inliers (refit on the same
      plane, same diameter mode); largest in-plane std of the center. Only
      the statistical scatter of this fit — use it to spot bad fits, not as
      a measurement weight (surface errors shared by nearby points are not
      in it).
    * ``normal_offset_mm``: median height of the points inside
      ``inside_frac × R`` minus that of the ring ``ring × R`` outside the
      rim, along ``circle.normal`` (a sticker on a face is positive when the
      normal points out of the face). ``None`` with fewer than ``min_points``
      on either side. Mostly the black print, which reads high: a quality
      value; the marker point uses the silver dot (:func:`marker_dot`).
    """
    pts = np.asarray(points, dtype=np.float64)
    mask = np.asarray(inlier_mask, dtype=bool)
    u, v = plane_uv_basis(circle.normal)
    xy = _to_uv(pts, circle.center, u, v)
    R = circle.radius_mm

    rim = xy[mask]
    centers = []
    if len(rim) >= 3:
        rng = np.random.default_rng(int(seed))
        for _ in range(int(n_bootstrap)):
            s = rim[rng.integers(0, len(rim), len(rim))]
            try:
                c, _ = fit_circle_2d_lsq(
                    s, diameter_mm=circle.diameter_mm, diameter_fixed=circle.diameter_fixed
                )
            except ValueError:
                continue
            centers.append(c)
    sigma = None
    if len(centers) >= 3:
        cov = np.cov(np.asarray(centers).T)
        sigma = float(np.sqrt(max(float(np.linalg.eigvalsh(cov)[-1]), 0.0)))

    hp = pts if height_points is None else height_points
    height = sticker_height(hp, circle, inside_frac=inside_frac, ring=ring, min_points=min_points, slab_mm=slab_mm)
    return {"center_sigma_mm": sigma, "n_bootstrap": len(centers), **height}


def sticker_height(
    points: np.ndarray,
    circle: Circle,
    *,
    inside_frac: float = 0.7,
    ring: tuple[float, float] = (1.1, 1.5),
    min_points: int = 5,
    slab_mm: float = 2.0,
) -> dict:
    """Height of a sticker's print (mostly the black part) above the ring around it.

    ``normal_offset_mm``, ``n_inside``, ``n_ring`` as in
    :func:`marker_circle_stats` (which calls this with its ``height_points``).
    A quality value: the marker point uses the silver dot (:func:`marker_dot`).
    """
    hp = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    u, v = plane_uv_basis(circle.normal)
    R = circle.radius_mm
    h = (hp - circle.center) @ circle.normal
    near = np.abs(h) <= slab_mm
    hp, h = hp[near], h[near]
    r = np.linalg.norm(_to_uv(hp, circle.center, u, v), axis=1)
    inside = h[r < inside_frac * R]
    outside = h[(r > ring[0] * R) & (r < ring[1] * R)]
    offset = None
    if len(outside) >= min_points and len(inside) >= min_points:
        offset = float(np.median(inside)) - float(np.median(outside))
    return {"normal_offset_mm": offset, "n_inside": int(len(inside)), "n_ring": int(len(outside))}


def ransac_circle(
    points: np.ndarray,
    threshold: float,
    n_iterations: int = 800,
    seed: int = 0,
    *,
    plane: Plane | None = None,
    diameter_mm: float | None = None,
    diameter_fixed: bool = False,
    diameter_tol_mm: float | None = None,
) -> tuple[Circle, np.ndarray]:
    """RANSAC circle in a supporting plane (fitted if ``plane`` is None)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if len(pts) < 3:
        raise ValueError("need at least 3 points")
    fixed = bool(diameter_fixed)
    if fixed and (diameter_mm is None or float(diameter_mm) <= 0):
        raise ValueError("diameter_fixed requires diameter_mm > 0")

    if plane is None:
        plane = fit_plane_lsq(pts)
    u, v = plane_uv_basis(plane.normal)
    origin = -plane.d * plane.normal
    xy = _to_uv(pts, origin, u, v)

    thresh = float(threshold)
    diam_tol = float(2.0 * thresh if diameter_tol_mm is None else diameter_tol_mm)
    fixed_diam = None if diameter_mm is None else float(diameter_mm)
    rng = np.random.default_rng(int(seed))
    best_count = -1
    best: Circle | None = None
    best_mask = np.zeros(len(pts), dtype=bool)

    for _ in range(max(1, int(n_iterations))):
        idx = _sample_indices(len(pts), 3, rng)
        # Lift three UV samples back... easier use 3D circumcircle and check
        # normal alignment with plane.
        circ = circle_from_three_points(pts[idx[0]], pts[idx[1]], pts[idx[2]])
        if circ is None:
            continue
        center, normal, radius = circ
        if abs(float(normal @ plane.normal)) < 0.85:
            continue
        hyp_diam = 2.0 * radius
        if fixed:
            assert fixed_diam is not None
            if abs(hyp_diam - fixed_diam) > diam_tol:
                continue
            diam = fixed_diam
        else:
            diam = hyp_diam
        # Project center onto supporting plane.
        center = center - plane.signed_distances(center.reshape(1, 3))[0] * plane.normal
        cir = Circle(
            center=center,
            normal=plane.normal,
            diameter_mm=diam,
            diameter_fixed=fixed,
        )
        # Combined residual: radial + out-of-plane
        radial = cir.distances(pts)
        plane_d = plane.distances(pts)
        mask = (radial <= thresh) & (plane_d <= thresh)
        count = int(np.count_nonzero(mask))
        if count > best_count:
            best_count = count
            best = cir
            best_mask = mask

    if best is None:
        c_xy, r = fit_circle_2d_lsq(
            xy, diameter_mm=diameter_mm, diameter_fixed=fixed
        )
        center = origin + c_xy[0] * u + c_xy[1] * v
        best = Circle(
            center=center,
            normal=plane.normal,
            diameter_mm=2.0 * r if not fixed else float(fixed_diam),
            diameter_fixed=fixed,
        )
        radial = best.distances(pts)
        plane_d = plane.distances(pts)
        best_mask = (radial <= thresh) & (plane_d <= thresh)

    return best, best_mask


def robust_fit_circle(
    points: np.ndarray,
    threshold: float | None = None,
    sigma_factor: float = 3.0,
    max_iterations: int = 40,
    *,
    init: Circle | None = None,
    plane: Plane | None = None,
    diameter_mm: float | None = None,
    diameter_fixed: bool = False,
    ransac_iterations: int = 600,
    seed: int = 0,
    min_inlier_fraction: float = 0.05,
) -> CircleFitResult:
    """Fit a circle on a locked supporting plane (2D center ± free diameter).

    ``plane`` (or ``init.plane`` / a one-shot robust plane fit) is fixed for
    the whole refine; the center is always ``origin + u·c_u + v·c_v`` on that
    plane.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if len(pts) < 3:
        raise ValueError("need at least 3 points")

    fixed = bool(diameter_fixed)
    if fixed and (diameter_mm is None or float(diameter_mm) <= 0):
        raise ValueError("diameter_fixed requires diameter_mm > 0")

    reasons: list[str] = []
    status = "ok"

    if plane is None:
        if init is not None:
            plane = init.plane
        else:
            pr = robust_fit_plane(pts, threshold=threshold, seed=seed)
            plane = pr.plane

    if init is None:
        boot = 1.0 if threshold is None else float(threshold)
        cir0, mask0 = ransac_circle(
            pts,
            boot,
            n_iterations=ransac_iterations,
            seed=seed,
            plane=plane,
            diameter_mm=diameter_mm,
            diameter_fixed=fixed,
        )
        n_ransac = ransac_iterations
    else:
        # Project seed center onto the locked plane.
        seed_c = np.asarray(init.center, dtype=np.float64).reshape(3)
        seed_c = seed_c - plane.signed_distances(seed_c.reshape(1, 3))[0] * plane.normal
        cir0 = Circle(
            center=seed_c,
            normal=plane.normal,
            diameter_mm=float(diameter_mm)
            if (fixed and diameter_mm is not None)
            else float(init.diameter_mm),
            diameter_fixed=fixed,
        )
        mask0 = np.ones(len(pts), dtype=bool)
        n_ransac = 0

    cir = cir0
    mask = mask0
    thresh = float(threshold) if threshold is not None else None
    converged = False
    u, v = plane_uv_basis(plane.normal)
    origin = -plane.d * plane.normal

    for it in range(int(max_iterations)):
        if int(np.count_nonzero(mask)) < 3:
            reasons.append("too_few_inliers")
            status = "fail"
            break
        inliers = pts[mask]
        xy = _to_uv(inliers, origin, u, v)
        try:
            c_xy, r = fit_circle_2d_lsq(
                xy, diameter_mm=diameter_mm, diameter_fixed=fixed
            )
        except ValueError:
            reasons.append("circle_fit_failed")
            status = "fail"
            break
        center = origin + c_xy[0] * u + c_xy[1] * v
        cir = Circle(
            center=center,
            normal=plane.normal,
            diameter_mm=2.0 * r,
            diameter_fixed=fixed,
        )
        radial = cir.residuals(pts)
        plane_d = plane.signed_distances(pts)
        # Use radial residual for adaptive threshold; gate with plane distance.
        if thresh is None:
            mad = mad_sigma(radial[mask] if np.any(mask) else radial, seed=seed + it)
            if not np.isfinite(mad) or mad <= 0:
                mad = float(np.median(np.abs(radial))) + 1e-9
            cur_thresh = float(sigma_factor * mad)
        else:
            cur_thresh = float(thresh)
        new_mask = (np.abs(radial) <= cur_thresh) & (np.abs(plane_d) <= cur_thresh)
        if np.array_equal(new_mask, mask):
            converged = True
            mask = new_mask
            thresh = cur_thresh
            break
        mask = new_mask
        thresh = cur_thresh
    else:
        thresh = float(thresh if thresh is not None else 1.0)

    if thresh is None:
        thresh = 1.0

    frac = float(np.count_nonzero(mask)) / float(len(pts))
    if frac < float(min_inlier_fraction):
        reasons.append("low_inlier_fraction")
        status = "suspect" if status == "ok" else status

    resid_all = cir.residuals(pts)
    resid_in = resid_all[mask] if np.any(mask) else resid_all[:0]
    return CircleFitResult(
        circle=cir,
        inlier_mask=mask,
        n_iterations=n_ransac + int(max_iterations),
        converged=converged,
        threshold=float(thresh),
        stats_inliers=residual_stats(resid_in),
        stats_all=residual_stats(resid_all),
        status=status,
        reasons=reasons,
    )


# Annulus half-widths (mm) of rim_fit_from_seed, widest first: each fit
# re-centres the next, narrower annulus.
RIM_SEED_BANDS_MM = (6.0, 3.0, 1.5)
# Half-width (mm, about the radius) of the band every rim fit is finished on
# (rim_fit_finish): one definition of a rim centre however the fit started.
RIM_FINISH_BAND_MM = 1.5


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
    centres (22 of 215 survey circles, up to 1 mm apart) instead of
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


# Where a sticker's marker point is measured (marker_dot): the face ring
# around it (× R) and the radius of its silver dot.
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
