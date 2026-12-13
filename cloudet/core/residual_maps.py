"""Grid maps of signed plane residuals.

Bins signed plane residuals onto an in-plane (u, v) grid aligned to the
face's minimum-area bounding rectangle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cloudet.core.array_backend import get_context
from cloudet.core.constants import MAX_SURFACE_MAP_BINS
from cloudet.core.plane_geometry import Plane, inplane_basis

__all__ = ["ResidualMapFrame", "ResidualMapOptions", "residual_uv_map", "grid_bins_for_span"]

# Residual-map grid limits when resolving ``bin_size_mm`` → bin counts.
_MAP_MIN_BINS = 8


def grid_bins_for_span(
    span_mm: float,
    bin_size_mm: float,
    *,
    min_bins: int = _MAP_MIN_BINS,
    max_bins: int = MAX_SURFACE_MAP_BINS,
) -> int:
    """Number of bins covering ``span_mm`` at about ``bin_size_mm`` per bin."""
    bs = max(float(bin_size_mm), 1e-9)
    if not np.isfinite(span_mm) or span_mm <= 0.0:
        return int(min_bins)
    return int(np.clip(int(np.ceil(float(span_mm) / bs)), min_bins, max_bins))


def _drop_interior(pts: np.ndarray) -> np.ndarray:
    """Points not strictly inside the polygon of the 8 extreme points (Akl–Toussaint).

    A point strictly inside a polygon whose corners are points of the set is
    never a hull vertex, so the hull of what is left is the same; the Python
    loop of the monotone chain then runs on a few hundred points, not 80k.
    """
    if len(pts) < 64:
        return pts
    x, y = pts[:, 0], pts[:, 1]
    keys = (x, y, x + y, x - y)
    corners = []
    for k in keys:
        corners.append(int(np.argmin(k)))
        corners.append(int(np.argmax(k)))
    poly = pts[np.unique(corners)]
    c = poly.mean(axis=0)
    ang = np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0])
    poly = poly[np.argsort(ang)]  # counter-clockwise
    if len(poly) < 3:
        return pts
    inside = np.ones(len(pts), dtype=bool)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        cross = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
        inside &= cross > 0  # strictly left of every edge
    return pts[~inside]


def _convex_hull_2d(xy: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain. Returns CCW hull vertices (N, 2)."""
    pts = np.asarray(xy, dtype=np.float64)
    if len(pts) == 0:
        return pts.reshape(0, 2)
    pts = _drop_interior(pts)
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]
    # Drop exact duplicates that break the chain.
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.any(pts[1:] != pts[:-1], axis=1)
    pts = pts[keep]
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _min_area_rect_rotation(xy: np.ndarray) -> np.ndarray:
    """2×2 matrix R with ``xy @ R.T`` axis-aligned to a min-area bounding rect.

    Uses convex-hull edges (rotating-calipers style). Falls back to identity
    when the cloud is too small or degenerate.
    """
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) < 3:
        return np.eye(2)
    # Hull of a capped subsample is enough for orientation and much faster
    # on multi-million-point faces.
    work = xy
    if len(work) > 80_000:
        rng = np.random.default_rng(0)
        work = work[rng.choice(len(work), 80_000, replace=False)]
    hull = _convex_hull_2d(work)
    if len(hull) < 2:
        return np.eye(2)

    best_area = np.inf
    best_R = np.eye(2)
    for i in range(len(hull)):
        edge = hull[(i + 1) % len(hull)] - hull[i]
        elen = float(np.linalg.norm(edge))
        if elen < 1e-12:
            continue
        c = edge[0] / elen
        s = edge[1] / elen
        # Rotate by -atan2 so this hull edge lies on +u.
        R = np.array([[c, s], [-s, c]], dtype=np.float64)
        rot = hull @ R.T
        area = float(
            (rot[:, 0].max() - rot[:, 0].min())
            * (rot[:, 1].max() - rot[:, 1].min())
        )
        if area < best_area:
            best_area = area
            best_R = R
    return best_R


def _aligned_inplane_basis(
    pts: np.ndarray,
    normal: np.ndarray,
    *,
    return_coords: bool = False,
):
    """In-plane basis aligned to the face's minimum-area bounding rectangle.

    Returns ``(u, v, center)``. If ``return_coords`` is True, also returns
    ``(uu, vv)`` — the already-projected in-plane coordinates, avoiding a
    second full ``(pts-center)@axis`` pass in callers.
    """
    pts = np.asarray(pts, dtype=np.float64)
    center = pts.mean(axis=0)
    u0, v0 = inplane_basis(np.asarray(normal, dtype=np.float64))
    if len(pts) < 3:
        if return_coords:
            zeros = np.zeros(len(pts), dtype=np.float64)
            return u0, v0, center, zeros, zeros
        return u0, v0, center

    xy = np.column_stack([(pts - center) @ u0, (pts - center) @ v0])
    xy -= xy.mean(axis=0)
    R = _min_area_rect_rotation(xy)
    if np.linalg.det(R) < 0:
        R = R.copy()
        R[:, 1] *= -1
    uv = xy @ R.T
    # Put the longer side on u, with deterministic signs.
    if (uv[:, 0].max() - uv[:, 0].min()) < (uv[:, 1].max() - uv[:, 1].min()):
        # Swap axes: [[0,1],[-1,0]] @ R, applied as row: xy @ (S @ R).T
        S = np.array([[0.0, 1.0], [-1.0, 0.0]])
        R = S @ R
        uv = xy @ R.T
    if abs(float(uv[:, 0].min())) > abs(float(uv[:, 0].max())):
        R = R.copy()
        R[0, :] *= -1
        uv[:, 0] *= -1
    if abs(float(uv[:, 1].min())) > abs(float(uv[:, 1].max())):
        R = R.copy()
        R[1, :] *= -1
        uv[:, 1] *= -1
    if np.linalg.det(R) < 0:
        R = R.copy()
        R[1, :] *= -1
        uv[:, 1] *= -1

    # R maps seed-frame coords → aligned coords: [u_seed, v_seed] @ R.T
    # so aligned axes expressed in 3D are rows of R in the (u0, v0) basis.
    u = R[0, 0] * u0 + R[0, 1] * v0
    v = R[1, 0] * u0 + R[1, 1] * v0
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    if np.dot(np.cross(u, v), normal) < 0:
        v = -v
        uv[:, 1] *= -1
    if return_coords:
        return u, v, center, uv[:, 0], uv[:, 1]
    return u, v, center


def align_inplane_frame(
    u_src: np.ndarray,
    v_src: np.ndarray,
    normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a source (u, v) frame onto ``normal``, keeping the same sense.

    Chooses 0° vs 180° about the normal so ``u``/``v`` stay closest to the
    source axes. Does not swap axes (a subset min-rect can do that).
    """
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    u_src = np.asarray(u_src, dtype=np.float64)
    v_src = np.asarray(v_src, dtype=np.float64)
    u = u_src - (u_src @ n) * n
    un = float(np.linalg.norm(u))
    if un < 1e-12:
        return inplane_basis(np.asarray(n, dtype=np.float64))
    u = u / un
    v = np.cross(n, u)
    v = v / np.linalg.norm(v)
    if (u @ u_src) + (v @ v_src) < 0.0:
        u = -u
        v = -v
    return u, v


@dataclass(frozen=True)
class ResidualMapOptions:
    """Choose the grid resolution and whether to keep each point's coordinates."""

    bins: int | tuple[int, int] | None = None
    bin_size_mm: float | None = None
    return_points: bool = False


@dataclass(frozen=True, eq=False)
class ResidualMapFrame:
    """Preserve a previous map's axes and centre in the next calculation."""

    u_axis: np.ndarray
    v_axis: np.ndarray
    center: np.ndarray | None = None


def residual_uv_map(
    points: np.ndarray,
    plane: Plane,
    mask: np.ndarray | None = None,
    bins: int | tuple[int, int] | None = ResidualMapOptions.bins,
    *,
    bin_size_mm: float | None = ResidualMapOptions.bin_size_mm,
    return_points: bool = ResidualMapOptions.return_points,
    compute_backend: str = "auto",
    u_axis: np.ndarray | None = None,
    v_axis: np.ndarray | None = None,
    center: np.ndarray | None = None,
    options: ResidualMapOptions | None = None,
    frame: ResidualMapFrame | None = None,
) -> dict:
    """Bin signed residuals in a frame aligned to the patch's minimum-area rectangle.

    Supply a frame to preserve an earlier fit's orientation. Set the grid
    by bin pitch in millimetres or by explicit counts. The result contains
    means, counts, signed residuals and the frame and bounds in u, v, n.
    Set ``options.return_points`` to include each point's in-plane coordinates.
    """
    if options is None:
        options = ResidualMapOptions(
            bins=bins,
            bin_size_mm=bin_size_mm,
            return_points=return_points,
        )
    if frame is not None:
        u_axis, v_axis, center = frame.u_axis, frame.v_axis, frame.center
    pts = np.asarray(points if mask is None else points[mask], dtype=np.float64)
    ctx = get_context(compute_backend, n_points=len(pts))
    u, v, center, uu, vv = _map_coordinates(pts, plane, u_axis, v_axis, center)
    normal = np.asarray(plane.normal, dtype=np.float64)
    nn = (pts - center) @ normal
    grid, nu, nv = _map_grid(uu, vv, options.bins, options.bin_size_mm)
    counts, sums, ue, ve, r = _residual_histograms(ctx, pts, plane, uu, vv, grid)
    with np.errstate(invalid="ignore"):
        mean_map = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)

    lo = np.array([uu.min(), vv.min(), nn.min()], dtype=np.float64)
    hi = np.array([uu.max(), vv.max(), nn.max()], dtype=np.float64)

    out = {
        "mean": mean_map,
        "counts": counts,
        "u_edges": ue,
        "v_edges": ve,
        "r": r,
        "u_axis": u,
        "v_axis": v,
        "center": center,
        "extents_uvn": (lo, hi),
        "n_used": int(len(r)),
        "bins_uv": (int(nu), int(nv)),
        "bin_size_mm": None if options.bin_size_mm is None else float(options.bin_size_mm),
    }
    if options.return_points:
        out["u"] = uu
        out["v"] = vv
    return out


def _map_coordinates(pts, plane, u_axis, v_axis, center):
    """Reuse the requested frame or align a frame to the planar patch."""
    if u_axis is not None and v_axis is not None:
        u, v = align_inplane_frame(u_axis, v_axis, plane.normal)
        if center is None:
            center = pts.mean(axis=0)
        else:
            center = np.asarray(center, dtype=np.float64)
        uu = (pts - center) @ u
        vv = (pts - center) @ v
    else:
        u, v, center, uu, vv = _aligned_inplane_basis(
            pts, plane.normal, return_coords=True
        )

    return u, v, center, uu, vv


def _map_grid(uu, vv, bins, bin_size_mm):
    """Resolve explicit bin counts or calculate them from the requested pitch."""
    u_span = float(uu.max() - uu.min()) if len(uu) else 0.0
    v_span = float(vv.max() - vv.min()) if len(vv) else 0.0
    if bin_size_mm is not None:
        nu = grid_bins_for_span(u_span, bin_size_mm)
        nv = grid_bins_for_span(v_span, bin_size_mm)
        grid = (nu, nv)
    elif bins is None:
        grid = 400
        nu = nv = 400
    elif isinstance(bins, tuple):
        grid = (int(bins[0]), int(bins[1]))
        nu, nv = grid
    else:
        grid = int(bins)
        nu = nv = grid

    return grid, nu, nv


def _residual_histograms(ctx, pts, plane, uu, vv, grid):
    """Accumulate residuals in the same bins used to count the points."""
    if ctx.name == "cupy":
        xp = ctx.xp
        pts_dev = ctx.to_device(pts)
        normal_dev = ctx.to_device(plane.normal)
        r_g = pts_dev @ normal_dev + plane.d
    else:
        r_g = None
        r = plane.signed_distances(pts)

    if ctx.name == "cupy":
        xp = ctx.xp
        uu_g = xp.asarray(uu)
        vv_g = xp.asarray(vv)
        counts, ue, ve = xp.histogram2d(uu_g, vv_g, bins=grid)
        sums, _, _ = xp.histogram2d(uu_g, vv_g, bins=[ue, ve], weights=r_g)
        counts = ctx.asnumpy(counts)
        ue = ctx.asnumpy(ue)
        ve = ctx.asnumpy(ve)
        sums = ctx.asnumpy(sums)
        r = ctx.asnumpy(r_g)
    else:
        counts, ue, ve = np.histogram2d(uu, vv, bins=grid)
        sums, _, _ = np.histogram2d(uu, vv, bins=[ue, ve], weights=r)
    return counts, sums, ue, ve, r
