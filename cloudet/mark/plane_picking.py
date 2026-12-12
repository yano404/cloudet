"""Find screen-ray candidates and select the points of a planar group."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from cloudet.core.neighbors import depth_layers_along_ray
from cloudet.core.picking import pick_plane_region

# The sampling ray's initial radius is a fraction of the Pick radius, with a floor in mm.
DEPTH_RADIUS_FRACTION = 0.3
MIN_DEPTH_RADIUS_MM = 2.0
# Search wider only when decimation makes the nearer surface sparse.
DEPTH_RADIUS_FACTORS = (1.0, 2.0, 4.0, 8.0)
MIN_DEPTH_LAYER_POINTS = 6
SOLID_DEPTH_LAYER_POINTS = 15


@dataclass(frozen=True)
class DepthLayer:
    """One candidate under a screen ray, in view coordinates."""

    seed: np.ndarray
    depth_mm: float
    n_points: int


def pick_depth_layers(points, hit, ray_origin, ray_direction, pick_radius_mm):
    """Find the ordered layers on the display ray, or use a supplied raw hit."""
    ray_radius = max(pick_radius_mm * DEPTH_RADIUS_FRACTION, MIN_DEPTH_RADIUS_MM)
    best = []
    for factor in DEPTH_RADIUS_FACTORS:
        layers = depth_layers_along_ray(
            points, ray_origin, ray_direction, cylinder_radius_mm=ray_radius * factor,
            min_points=MIN_DEPTH_LAYER_POINTS,
        )
        if len(layers) > len(best):
            best = layers
        if layers and layers[0]["n_points"] >= SOLID_DEPTH_LAYER_POINTS:
            best = layers
            break
    if best or hit is None:
        return tuple(DepthLayer(**layer) for layer in best)
    return (DepthLayer(hit, 0.0, 1),)


def depth_search_radius(pick_radius_mm):
    """Largest ray radius used to find a sparse displayed surface."""
    return max(pick_radius_mm * DEPTH_RADIUS_FRACTION, MIN_DEPTH_RADIUS_MM) * max(DEPTH_RADIUS_FACTORS)


def pick_group_plane(points, seed, grid, detection, compute, grid_build_seconds):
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
