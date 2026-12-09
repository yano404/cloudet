"""Click-driven region extraction (GUI-independent logic).

**Planes:** fit a local plane near the click, progressively expand the
in-plane region, then accumulate the connected component on the face.

**Cylinders:** filter a seed ball to a radial shell about an estimated or
user-seeded axis (``pick_cylinder_region`` /
``pick_cylinder_region_from_cylinder``), with optional shell thickness
from ``PickParams``.
"""

from __future__ import annotations

import time
import weakref
from dataclasses import replace

import numpy as np

from cloudet.core.array_backend import DevicePoints, get_context
from cloudet.core.plane import Plane, fit_plane_lsq

__all__ = [
    "PickParams",
    "pick_plane_region",
    "pick_cylinder_region",
    "pick_cylinder_region_from_cylinder",
    "resolve_cylinder_shell_mm",
]


from cloudet.core.cylinder_picking import (
    pick_cylinder_region,
    pick_cylinder_region_from_cylinder,
    resolve_cylinder_shell_mm,
)
from cloudet.core.plane_pick_candidates import (
    PickParams,
    _connected_indices,
    _fit_local_plane,
    _sample_indices,
    _select_candidates,
)

_EXPAND_MAX_CELLS = 160
# Refits after the first accumulation look only at points within
# accumulate_threshold_mm + this of the first plane (see _SlabPool).
_SLAB_POOL_MARGIN_MM = 3.0
# Below this many shell points, the cylinder pick cannot seed a fit.


def _fit_plane_on_indices(
    points: np.ndarray,
    idx: np.ndarray,
    params: PickParams,
    *,
    compute_backend: str = "auto",
) -> Plane:
    """LSQ plane fit, subsampling when the candidate set is huge."""
    n = len(idx)
    cap = int(params.refine_max_points)
    if n <= cap:
        return fit_plane_lsq(points[idx], compute_backend=compute_backend)
    rng = np.random.default_rng(params.seed)
    sub = _sample_indices(n, cap, rng)
    return fit_plane_lsq(points[idx[sub]], compute_backend=compute_backend)


def _refine_subset(
    points: np.ndarray,
    clicked: np.ndarray,
    params: PickParams,
) -> np.ndarray:
    """Downsample for progressive rounds."""
    n = len(points)
    cap = int(params.refine_max_points)
    if n <= cap:
        return points

    rng = np.random.default_rng(params.seed)
    pool = min(n, max(cap * 4, cap))
    cand = _sample_indices(n, pool, rng)
    clicked = np.asarray(clicked, dtype=np.float64)
    d = np.linalg.norm(points[cand] - clicked, axis=1)
    order = np.argsort(d)
    n_near = cap // 2
    near = cand[order[:n_near]]
    far = cand[order[n_near:]]
    n_far = cap - len(near)
    if len(far) > n_far:
        far = far[_sample_indices(len(far), n_far, rng)]
    return points[np.concatenate([near, far])]


def _expand_params(params: PickParams, radius_mm: float) -> PickParams:
    cs = max(params.cell_size_mm, (2.0 * radius_mm) / _EXPAND_MAX_CELLS)
    return replace(params, cell_size_mm=cs, min_points_per_cell=1)


def _progressive_refine_plane(
    points: np.ndarray,
    clicked: np.ndarray,
    plane: Plane,
    params: PickParams,
    *,
    compute_backend: str = "auto",
) -> tuple[Plane, float]:
    """Expand in-plane radius from the click, refitting the plane each round."""
    R0 = float(params.local_radius_mm)
    if params.expand_step_mm <= 0 or params.max_expand_rounds <= 0:
        cap = params.max_inplane_radius_mm
        return plane, float(cap) if cap is not None else R0

    work = _refine_subset(points, clicked, params)
    R = R0
    max_R = params.max_inplane_radius_mm
    if max_R is not None and max_R < R:
        max_R = R

    prev_n = np.asarray(plane.normal, dtype=np.float64)
    for _ in range(int(params.max_expand_rounds)):
        idx = _select_candidates(
            work,
            plane,
            clicked,
            _expand_params(params, R),
            inplane_radius_mm=R,
            connect=False,
            compute_backend=compute_backend,
        )
        if len(idx) < 3:
            break
        plane = fit_plane_lsq(work[idx], compute_backend=compute_backend)

        nrm = np.asarray(plane.normal, dtype=np.float64)
        settled = float(np.abs(nrm @ prev_n)) > 0.999995
        prev_n = nrm

        at_cap = max_R is not None and R >= max_R - 1e-12
        if at_cap:
            break

        R_next = R + float(params.expand_step_mm)
        if max_R is not None:
            R_next = min(R_next, float(max_R))

        idx_next = _select_candidates(
            work,
            plane,
            clicked,
            _expand_params(params, R_next),
            inplane_radius_mm=R_next,
            connect=False,
            compute_backend=compute_backend,
        )
        if len(idx_next) <= len(idx):
            break
        if settled and len(idx_next) < int(1.05 * len(idx)):
            if max_R is not None:
                R = float(max_R)
                idx_cap = _select_candidates(
                    work,
                    plane,
                    clicked,
                    _expand_params(params, R),
                    inplane_radius_mm=R,
                    connect=False,
                    compute_backend=compute_backend,
                )
                if len(idx_cap) >= 3:
                    plane = fit_plane_lsq(work[idx_cap], compute_backend=compute_backend)
            break
        R = R_next

    return plane, float(R)


_BOUNDS: dict = {}  # id(points) -> (weakref to points, lo, hi); clouds are not edited in place


def _bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bounding box of ``points``, remembered per array (a column at a time: 7x faster than axis=0)."""
    hit = _BOUNDS.get(id(points))
    if hit is not None and hit[0]() is points:
        return hit[1], hit[2]
    lo = np.array([points[:, k].min() for k in range(3)])
    hi = np.array([points[:, k].max() for k in range(3)])
    try:
        ref = weakref.ref(points)
    except TypeError:
        return lo, hi
    for key in [k for k, v in _BOUNDS.items() if v[0]() is None] + list(_BOUNDS)[:-3]:
        _BOUNDS.pop(key, None)
    _BOUNDS[id(points)] = (ref, lo, hi)
    return lo, hi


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
    cap = params.max_inplane_radius_mm
    dist_s = lsq_s = connect_s = 0.0

    t0 = time.perf_counter()
    pool = None
    if cap is None and get_context(compute_backend, n_points=len(points)).name != "cupy":
        pool = _SlabPool(points, plane, params.accumulate_threshold_mm, _SLAB_POOL_MARGIN_MM)
        idx = pool.first
    else:
        idx = _select_candidates(
            points,
            plane,
            clicked,
            params,
            inplane_radius_mm=cap,
            connect=False,
            compute_backend=compute_backend,
            device_points=device_points,
        )
    dist_s += time.perf_counter() - t0
    if len(idx) == 0:
        raise ValueError("accumulation selected no points")

    for _ in range(max(0, int(params.final_refit_rounds))):
        if len(idx) < 3:
            break
        t1 = time.perf_counter()
        new_plane = _fit_plane_on_indices(
            points, idx, params, compute_backend=compute_backend
        )
        lsq_s += time.perf_counter() - t1
        t2 = time.perf_counter()
        if pool is not None:
            new_idx = pool.select(new_plane)
        else:
            new_idx = _select_candidates(
                points,
                new_plane,
                clicked,
                params,
                inplane_radius_mm=cap,
                connect=False,
                compute_backend=compute_backend,
                device_points=device_points,
            )
        dist_s += time.perf_counter() - t2
        if len(new_idx) < 3:
            break
        grew = abs(len(new_idx) - len(idx)) / max(len(idx), 1)
        plane, idx = new_plane, new_idx
        if grew < params.final_refit_tolerance:
            break

    if params.connect and len(idx):
        t3 = time.perf_counter()
        idx = _connected_indices(
            points,
            idx,
            plane,
            clicked,
            params,
            compute_backend=compute_backend,
            device_points=device_points,
        )
        connect_s = time.perf_counter() - t3

    if timings is not None:
        timings["accumulate_dist_s"] = timings.get("accumulate_dist_s", 0.0) + dist_s
        timings["accumulate_lsq_s"] = timings.get("accumulate_lsq_s", 0.0) + lsq_s
        timings["accumulate_connect_s"] = (
            timings.get("accumulate_connect_s", 0.0) + connect_s
        )
        timings["n_candidates"] = int(len(idx))
        if pool is not None:
            timings["accumulate_full_scans"] = pool.n_full_scans
    return idx, plane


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

    t0 = time.perf_counter()
    plane = _fit_local_plane(
        points[neighbor_idx], params, compute_backend=compute_backend
    )
    local_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    plane, _final_R = _progressive_refine_plane(
        points, clicked, plane, params, compute_backend=compute_backend
    )
    progressive_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    idx, plane = _accumulate_with_refit(
        points,
        clicked,
        plane,
        params,
        compute_backend=compute_backend,
        device_points=device_points,
        timings=timings,
    )
    accumulate_s = time.perf_counter() - t2

    if timings is not None:
        timings.update({
            "local_fit_s": local_s,
            "progressive_s": progressive_s,
            "accumulate_s": accumulate_s,
        })
    return idx, plane
