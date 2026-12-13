"""Find screen-ray candidates and select the points of a planar plane."""

from __future__ import annotations

from time import perf_counter
from cloudet.core.picking import pick_plane_region



def pick_mark_plane(points, seed, grid, detection, compute, grid_build_seconds):
    """Extract a plane from the full point cloud and return its Pick timings."""
    started = perf_counter()
    radius = float(detection.local_radius_mm)
    neighbors = grid.radius_indices(seed, radius)
    queried = perf_counter() - started
    timings = {
        "grid_build_s": grid_build_seconds,
        "neighbor_query_s": queried,
        "neighbor_s": grid_build_seconds + queried,
        "n_neighbors": len(neighbors),
        "seed_radius_mm": radius,
        "fit_kind": "plane",
        "compute_backend": compute,
        "ransac_backend": detection.ransac_backend,
    }
    indices, plane = pick_plane_region(points, seed, neighbors, detection, compute_backend=compute, timings=timings)
    return indices, plane, timings
