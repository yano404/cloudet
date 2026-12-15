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
# Bin count on each axis when the grid resolution is unspecified.
_MAP_DEFAULT_BINS = 400


def grid_bins_for_span(
    span_mm: float,
    bin_size_mm: float,
    *,
    min_bins: int = _MAP_MIN_BINS,
    max_bins: int = MAX_SURFACE_MAP_BINS,
) -> int:
    """Number of bins covering ``span_mm`` at about ``bin_size_mm`` per bin."""
    pitch = max(float(bin_size_mm), 1e-9)
    if not np.isfinite(span_mm) or span_mm <= 0.0:
        return int(min_bins)
    return int(np.clip(int(np.ceil(float(span_mm) / pitch)), min_bins, max_bins))


def _aligned_inplane_basis(
    points: np.ndarray,
    normal: np.ndarray,
    *,
    return_coords: bool = False,
):
    """In-plane basis aligned to the face's minimum-area bounding rectangle.

    Return both axes and the centre. Optionally retain the projected coordinates
    to avoid projecting the same points again after alignment.
    """
    points = np.asarray(points, dtype=np.float64)
    center = points.mean(axis=0)
    seed_u, seed_v = inplane_basis(np.asarray(normal, dtype=np.float64))
    if len(points) < 3:
        if return_coords:
            zeros = np.zeros(len(points), dtype=np.float64)
            return seed_u, seed_v, center, zeros, zeros
        return seed_u, seed_v, center

    xy = np.column_stack([(points - center) @ seed_u, (points - center) @ seed_v])
    xy -= xy.mean(axis=0)
    rotation = minimum_area_rotation(xy)
    if np.linalg.det(rotation) < 0:
        rotation = rotation.copy()
        rotation[:, 1] *= -1
    uv = xy @ rotation.T
    # Put the longer side on u, with deterministic signs.
    if (uv[:, 0].max() - uv[:, 0].min()) < (uv[:, 1].max() - uv[:, 1].min()):
        # Rotate by a quarter turn so the longer side follows u.
        quarter_turn = np.array([[0.0, 1.0], [-1.0, 0.0]])
        rotation = quarter_turn @ rotation
        uv = xy @ rotation.T
    if abs(float(uv[:, 0].min())) > abs(float(uv[:, 0].max())):
        rotation = rotation.copy()
        rotation[0, :] *= -1
        uv[:, 0] *= -1
    if abs(float(uv[:, 1].min())) > abs(float(uv[:, 1].max())):
        rotation = rotation.copy()
        rotation[1, :] *= -1
        uv[:, 1] *= -1
    if np.linalg.det(rotation) < 0:
        rotation = rotation.copy()
        rotation[1, :] *= -1
        uv[:, 1] *= -1

    # The rotation rows express the aligned axes in the seed basis.
    u = rotation[0, 0] * seed_u + rotation[0, 1] * seed_v
    v = rotation[1, 0] * seed_u + rotation[1, 1] * seed_v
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
    unit_normal = np.asarray(normal, dtype=np.float64)
    unit_normal = unit_normal / np.linalg.norm(unit_normal)
    u_src = np.asarray(u_src, dtype=np.float64)
    v_src = np.asarray(v_src, dtype=np.float64)
    u = u_src - (u_src @ unit_normal) * unit_normal
    projected_length = float(np.linalg.norm(u))
    if projected_length < 1e-12:
        return inplane_basis(np.asarray(unit_normal, dtype=np.float64))
    u = u / projected_length
    v = np.cross(unit_normal, u)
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
    selected_points = np.asarray(points if mask is None else points[mask], dtype=np.float64)
    context = get_context(compute_backend, n_points=len(selected_points))
    u, v, center, u_coordinates, v_coordinates = _map_coordinates(selected_points, plane, u_axis, v_axis, center)
    normal = np.asarray(plane.normal, dtype=np.float64)
    normal_coordinates = (selected_points - center) @ normal
    grid, u_bins, v_bins = _map_grid(u_coordinates, v_coordinates, options.bins, options.bin_size_mm)
    counts, sums, u_edges, v_edges, residuals = _residual_histograms(
        context, selected_points, plane, u_coordinates, v_coordinates, grid,
    )
    with np.errstate(invalid="ignore"):
        mean_map = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)

    lower = np.array([u_coordinates.min(), v_coordinates.min(), normal_coordinates.min()], dtype=np.float64)
    upper = np.array([u_coordinates.max(), v_coordinates.max(), normal_coordinates.max()], dtype=np.float64)

    result = {
        "mean": mean_map,
        "counts": counts,
        "u_edges": u_edges,
        "v_edges": v_edges,
        "r": residuals,
        "u_axis": u,
        "v_axis": v,
        "center": center,
        "extents_uvn": (lower, upper),
        "n_used": int(len(residuals)),
        "bins_uv": (int(u_bins), int(v_bins)),
        "bin_size_mm": None if options.bin_size_mm is None else float(options.bin_size_mm),
    }
    if options.return_points:
        result["u"] = u_coordinates
        result["v"] = v_coordinates
    return result


def _map_coordinates(selected_points, plane, u_axis, v_axis, center):
    """Reuse the requested frame or align a frame to the planar patch."""
    if u_axis is not None and v_axis is not None:
        u, v = align_inplane_frame(u_axis, v_axis, plane.normal)
        if center is None:
            center = selected_points.mean(axis=0)
        else:
            center = np.asarray(center, dtype=np.float64)
        u_coordinates = (selected_points - center) @ u
        v_coordinates = (selected_points - center) @ v
    else:
        u, v, center, u_coordinates, v_coordinates = _aligned_inplane_basis(
            selected_points, plane.normal, return_coords=True
        )

    return u, v, center, u_coordinates, v_coordinates


def _map_grid(u_coordinates, v_coordinates, bins, bin_size_mm):
    """Resolve explicit bin counts or calculate them from the requested pitch."""
    u_span = float(u_coordinates.max() - u_coordinates.min()) if len(u_coordinates) else 0.0
    v_span = float(v_coordinates.max() - v_coordinates.min()) if len(v_coordinates) else 0.0
    if bin_size_mm is not None:
        u_bins = grid_bins_for_span(u_span, bin_size_mm)
        v_bins = grid_bins_for_span(v_span, bin_size_mm)
        grid = (u_bins, v_bins)
    elif bins is None:
        grid = _MAP_DEFAULT_BINS
        u_bins = v_bins = _MAP_DEFAULT_BINS
    elif isinstance(bins, tuple):
        grid = (int(bins[0]), int(bins[1]))
        u_bins, v_bins = grid
    else:
        grid = int(bins)
        u_bins = v_bins = grid

    return grid, u_bins, v_bins


def _residual_histograms(context, points, plane, u_coordinates, v_coordinates, grid):
    """Accumulate residuals in the same bins used to count the points."""
    if context.name != "cupy":
        residuals = plane.signed_distances(points)
        return (*_bin_residuals(np, u_coordinates, v_coordinates, grid, residuals), residuals)

    device_points = context.to_device(points)
    device_normal = context.to_device(plane.normal)
    residuals = device_points @ device_normal + plane.d
    arrays = context.xp
    counts, sums, u_edges, v_edges = _bin_residuals(
        arrays, arrays.asarray(u_coordinates), arrays.asarray(v_coordinates), grid, residuals,
    )
    counts, u_edges, v_edges, sums, residuals = map(context.asnumpy, (counts, u_edges, v_edges, sums, residuals))
    return counts, sums, u_edges, v_edges, residuals


def _bin_residuals(arrays, u_coordinates, v_coordinates, grid, residuals):
    """Count points and sum residuals using one set of bin edges."""
    counts, u_edges, v_edges = arrays.histogram2d(u_coordinates, v_coordinates, bins=grid)
    sums, _, _ = arrays.histogram2d(u_coordinates, v_coordinates, bins=[u_edges, v_edges], weights=residuals)
    return counts, sums, u_edges, v_edges
