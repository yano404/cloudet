"""Grid maps of signed plane residuals.

Bins signed plane residuals onto an in-plane (u, v) grid aligned to the
face's minimum-area bounding rectangle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cloudet.core.array_backend import get_context
from cloudet.core.constants import MAX_SURFACE_MAP_BINS
from cloudet.core.planar_extent import minimum_area_rotation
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
    R = minimum_area_rotation(xy)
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


def _residual_histograms(context, points, plane, uu, vv, grid):
    """Accumulate residuals in the same bins used to count the points."""
    if context.name != "cupy":
        residuals = plane.signed_distances(points)
        return (*_bin_residuals(np, uu, vv, grid, residuals), residuals)

    device_points = context.to_device(points)
    device_normal = context.to_device(plane.normal)
    residuals = device_points @ device_normal + plane.d
    arrays = context.xp
    counts, sums, u_edges, v_edges = _bin_residuals(arrays, arrays.asarray(uu), arrays.asarray(vv), grid, residuals)
    counts, u_edges, v_edges, sums, residuals = map(context.asnumpy, (counts, u_edges, v_edges, sums, residuals))
    return counts, sums, u_edges, v_edges, residuals


def _bin_residuals(arrays, uu, vv, grid, residuals):
    """Count points and sum residuals using one set of bin edges."""
    counts, u_edges, v_edges = arrays.histogram2d(uu, vv, bins=grid)
    sums, _, _ = arrays.histogram2d(uu, vv, bins=[u_edges, v_edges], weights=residuals)
    return counts, sums, u_edges, v_edges
