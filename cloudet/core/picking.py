"""Click-driven region extraction (GUI-independent logic).

**Planes:** fit a local plane near the click, progressively expand the
in-plane region, then accumulate the connected component on the face.
"""

from __future__ import annotations

import time
import weakref
from dataclasses import replace

import numpy as np

from cloudet.core.array_backend import DevicePoints, get_context
from cloudet.core.calculation_errors import SurfaceExtractionRefused
from cloudet.core.constants import (
    PICK_MIN_CANDIDATE_GROWTH_RATIO,
    PICK_RADIUS_COMPARISON_MM,
    PICK_SETTLED_NORMAL_COSINE,
)
from cloudet.core.plane import Plane, fit_plane_lsq

__all__ = [
    "PickParams",
    "pick_plane_region",
]


from cloudet.core.plane_pick_candidates import (
    PickParams,
    connected_pick_indices,
    fit_pick_seed_plane,
    select_plane_pick_candidates,
)
from cloudet.core.sampling import sample_indices

_EXPAND_MAX_CELLS = 160
# Refits after the first accumulation look only at points within
# accumulate_threshold_mm + this of the first plane (see _SlabPool).
_SLAB_POOL_MARGIN_MM = 3.0


def _fit_plane_on_indices(
    points: np.ndarray,
    candidate_indices: np.ndarray,
    params: PickParams,
    *,
    compute_backend: str = "auto",
) -> Plane:
    """LSQ plane fit, subsampling when the candidate set is huge."""
    count = len(candidate_indices)
    max_refit_points = int(params.refine_max_points)
    if count <= max_refit_points:
        return fit_plane_lsq(points[candidate_indices], compute_backend=compute_backend)
    random = np.random.default_rng(params.seed)
    sample = sample_indices(count, max_refit_points, random, sparse_draws=True)
    return fit_plane_lsq(points[candidate_indices[sample]], compute_backend=compute_backend)


def _refine_subset(
    points: np.ndarray,
    clicked: np.ndarray,
    params: PickParams,
) -> np.ndarray:
    """Downsample for progressive rounds."""
    count = len(points)
    max_refit_points = int(params.refine_max_points)
    if count <= max_refit_points:
        return points

    random = np.random.default_rng(params.seed)
    sample_size = min(count, max(max_refit_points * 4, max_refit_points))
    sample = sample_indices(count, sample_size, random, sparse_draws=True)
    clicked = np.asarray(clicked, dtype=np.float64)
    distances = np.linalg.norm(points[sample] - clicked, axis=1)
    order = np.argsort(distances)
    keep_near = max_refit_points // 2
    nearest = sample[order[:keep_near]]
    remaining = sample[order[keep_near:]]
    keep_remaining = max_refit_points - len(nearest)
    if len(remaining) > keep_remaining:
        remaining = remaining[sample_indices(len(remaining), keep_remaining, random, sparse_draws=True)]
    return points[np.concatenate([nearest, remaining])]


def _expand_params(params: PickParams, radius_mm: float) -> PickParams:
    cell_size = max(params.cell_size_mm, (2.0 * radius_mm) / _EXPAND_MAX_CELLS)
    return replace(params, cell_size_mm=cell_size, min_points_per_cell=1)


def _progressive_refine_plane(
    points: np.ndarray,
    clicked: np.ndarray,
    plane: Plane,
    params: PickParams,
    *,
    compute_backend: str = "auto",
) -> tuple[Plane, float]:
    """Expand in-plane radius from the click, refitting the plane each round."""
    initial_radius = float(params.local_radius_mm)
    if params.expand_step_mm <= 0 or params.max_expand_rounds <= 0:
        cap = params.max_inplane_radius_mm
        return plane, float(cap) if cap is not None else initial_radius

    working_points = _refine_subset(points, clicked, params)
    radius = initial_radius
    radius_limit = params.max_inplane_radius_mm
    if radius_limit is not None and radius_limit < radius:
        radius_limit = radius

    def candidates(radius):
        return select_plane_pick_candidates(
            working_points, plane, clicked, _expand_params(params, radius),
            inplane_radius_mm=radius, connect=False, compute_backend=compute_backend,
        )

    previous_normal = np.asarray(plane.normal, dtype=np.float64)
    for _ in range(int(params.max_expand_rounds)):
        candidate_indices = candidates(radius)
        if len(candidate_indices) < 3:
            break
        plane = fit_plane_lsq(working_points[candidate_indices], compute_backend=compute_backend)

        fitted_normal = np.asarray(plane.normal, dtype=np.float64)
        settled = float(np.abs(fitted_normal @ previous_normal)) > PICK_SETTLED_NORMAL_COSINE
        previous_normal = fitted_normal

        at_cap = radius_limit is not None and radius >= radius_limit - PICK_RADIUS_COMPARISON_MM
        if at_cap:
            break

        next_radius = radius + float(params.expand_step_mm)
        if radius_limit is not None:
            next_radius = min(next_radius, float(radius_limit))

        next_indices = candidates(next_radius)
        if len(next_indices) <= len(candidate_indices):
            break
        if settled and len(next_indices) < int(PICK_MIN_CANDIDATE_GROWTH_RATIO * len(candidate_indices)):
            if radius_limit is not None:
                radius = float(radius_limit)
                indices_at_limit = candidates(radius)
                if len(indices_at_limit) >= 3:
                    plane = fit_plane_lsq(working_points[indices_at_limit], compute_backend=compute_backend)
            break
        radius = next_radius

    return plane, float(radius)


_BOUNDS: dict = {}  # Array identity to weak reference and bounds, for immutable clouds.


def _bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remember the bounding box of each cloud to avoid scanning it on every pick."""
    hit = _BOUNDS.get(id(points))
    if hit is not None and hit[0]() is points:
        return hit[1], hit[2]
    lower = np.array([points[:, k].min() for k in range(3)])
    upper = np.array([points[:, k].max() for k in range(3)])
    try:
        point_reference = weakref.ref(points)
    except TypeError:
        return lower, upper
    for key in [k for k, entry in _BOUNDS.items() if entry[0]() is None] + list(_BOUNDS)[:-3]:
        _BOUNDS.pop(key, None)
    _BOUNDS[id(points)] = (point_reference, lower, upper)
    return lower, upper


class _SlabPool:
    """Candidates for the refits of one accumulation, cut once (NumPy, no in-plane cap).

    The first plane's distances are computed for every point once; the points
    within ``threshold + margin`` form the pool. A point outside the pool can
    be within ``threshold`` of a later plane only if the two planes' distances
    differ by more than ``margin`` somewhere in the cloud's bounding box. That
    difference is linear in position, so it is checked at the box's 8
    corners; when it is too large the full cloud is scanned again. Either way
    the selected indices are exactly those of a full scan.
    """

    def __init__(self, points: np.ndarray, plane: Plane, threshold: float, margin: float):
        self.points = points
        self.plane = plane
        self.threshold = float(threshold)
        self.margin = float(margin)
        d = plane.distances(points)
        self.first = np.flatnonzero(d <= self.threshold)
        self.pool = np.flatnonzero(d <= self.threshold + self.margin)
        lo, hi = _bounds(points)
        self.corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        self.n_full_scans = 1

    def _covers(self, plane: Plane) -> bool:
        n0, d0 = np.asarray(self.plane.normal, dtype=np.float64), float(self.plane.d)
        n1, d1 = np.asarray(plane.normal, dtype=np.float64), float(plane.d)
        best = np.inf
        for sign in (1.0, -1.0):  # (n, d) and (-n, -d) are the same plane
            diff = self.corners @ (sign * n1 - n0) + (sign * d1 - d0)
            best = min(best, float(np.max(np.abs(diff))))
        scale = float(np.max(np.abs(self.corners))) + 1.0
        return best <= self.margin - 1e-9 * scale

    def select(self, plane: Plane) -> np.ndarray:
        if self._covers(plane):
            return self.pool[plane.distances(self.points[self.pool]) <= self.threshold]
        self.n_full_scans += 1
        return np.flatnonzero(plane.distances(self.points) <= self.threshold)


def _accumulate_with_refit(
    points: np.ndarray,
    clicked: np.ndarray,
    plane: Plane,
    params: PickParams,
    *,
    compute_backend: str = "auto",
    device_points: DevicePoints | None = None,
    timings: dict | None = None,
) -> tuple[np.ndarray, Plane]:
    """Accumulate on the full cloud, refitting until the region stabilises."""
    start = time.perf_counter()
    pool, candidate_indices, select = _accumulation_candidates(points, clicked, plane, params, compute_backend, device_points)
    distance_seconds = time.perf_counter() - start
    if len(candidate_indices) == 0:
        raise SurfaceExtractionRefused("accumulation selected no points")
    candidate_indices, plane, extra_distance_seconds, fit_seconds = _stabilize_candidates(
        points, candidate_indices, plane, params, compute_backend, select,
    )
    distance_seconds += extra_distance_seconds
    connectivity_seconds = 0.0

    if params.connect and len(candidate_indices):
        connectivity_start = time.perf_counter()
        candidate_indices = connected_pick_indices(
            points,
            candidate_indices,
            plane,
            clicked,
            params,
            compute_backend=compute_backend,
            device_points=device_points,
        )
        connectivity_seconds = time.perf_counter() - connectivity_start

    if timings is not None:
        timings["accumulate_dist_s"] = timings.get("accumulate_dist_s", 0.0) + distance_seconds
        timings["accumulate_lsq_s"] = timings.get("accumulate_lsq_s", 0.0) + fit_seconds
        timings["accumulate_connect_s"] = (
            timings.get("accumulate_connect_s", 0.0) + connectivity_seconds
        )
        timings["n_candidates"] = int(len(candidate_indices))
        if pool is not None:
            timings["accumulate_full_scans"] = pool.n_full_scans
    return candidate_indices, plane


def _accumulation_candidates(points, clicked, plane, params, compute_backend, device_points):
    """Use a reusable slab or query the whole cloud around each fitted plane."""
    cap = params.max_inplane_radius_mm
    if cap is None and get_context(compute_backend, n_points=len(points)).name != "cupy":
        pool = _SlabPool(points, plane, params.accumulate_threshold_mm, _SLAB_POOL_MARGIN_MM)
        return pool, pool.first, pool.select

    def select(candidate):
        return select_plane_pick_candidates(
            points, candidate, clicked, params, inplane_radius_mm=cap, connect=False,
            compute_backend=compute_backend, device_points=device_points,
        )

    return None, select(plane), select


def _stabilize_candidates(points, candidate_indices, plane, params, compute_backend, select):
    """Refit until another pass changes too few candidates."""
    distance_seconds = fit_seconds = 0.0
    for _ in range(max(0, int(params.final_refit_rounds))):
        if len(candidate_indices) < 3:
            break
        fit_start = time.perf_counter()
        next_plane = _fit_plane_on_indices(
            points, candidate_indices, params, compute_backend=compute_backend
        )
        fit_seconds += time.perf_counter() - fit_start
        distance_start = time.perf_counter()
        next_indices = select(next_plane)
        distance_seconds += time.perf_counter() - distance_start
        if len(next_indices) < 3:
            break
        size_change = abs(len(next_indices) - len(candidate_indices)) / max(len(candidate_indices), 1)
        plane, candidate_indices = next_plane, next_indices
        if size_change < params.final_refit_tolerance:
            break

    return candidate_indices, plane, distance_seconds, fit_seconds


def pick_plane_region(
    points: np.ndarray,
    clicked: np.ndarray,
    neighbor_idx: np.ndarray,
    params: PickParams = PickParams(),
    *,
    compute_backend: str = "auto",
    timings: dict | None = None,
) -> tuple[np.ndarray, Plane]:
    """Extract a plane-candidate region around a click."""
    points = np.asarray(points, dtype=np.float64)
    neighbor_idx = np.asarray(neighbor_idx, dtype=np.int64)
    clicked = np.asarray(clicked, dtype=np.float64)
    device_points = DevicePoints.create(points, compute_backend)

    fit_start = time.perf_counter()
    plane = fit_pick_seed_plane(
        points[neighbor_idx], params, compute_backend=compute_backend
    )
    local_fit_seconds = time.perf_counter() - fit_start

    expansion_start = time.perf_counter()
    plane, _final_radius = _progressive_refine_plane(
        points, clicked, plane, params, compute_backend=compute_backend
    )
    expansion_seconds = time.perf_counter() - expansion_start

    accumulation_start = time.perf_counter()
    selected_indices, plane = _accumulate_with_refit(
        points,
        clicked,
        plane,
        params,
        compute_backend=compute_backend,
        device_points=device_points,
        timings=timings,
    )
    accumulation_seconds = time.perf_counter() - accumulation_start

    if timings is not None:
        timings.update({
            "local_fit_s": local_fit_seconds,
            "progressive_s": expansion_seconds,
            "accumulate_s": accumulation_seconds,
        })
    return selected_indices, plane
