"""The data the Face dock draws for a fitted plane, as pure functions.

``plane_uv_data`` take the plane's points and the
display settings and return the slot contents the dock keeps for the entity
(``uv``, ``uv_basis``, ``uv_local_idx``, ``residual_hist``). They read nothing
of the window, so they can run off the UI thread (``UvPanel`` decides when).
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from cloudet.core.plane import mad_sigma
from cloudet.core.residual_maps import residual_uv_map
from cloudet.data.schema import plane_from_json

__all__ = ["face_samples", "plane_uv_data", "residual_hist_from_r"]


def residual_hist_from_r(r: np.ndarray, *, threshold_mm: float, mad_mm: float | None = None) -> dict | None:
    """Histogram of residuals ``r`` in ±``threshold_mm`` (81 bins), with the MAD σ and the count outside."""
    r = np.asarray(r, dtype=np.float64)
    if r.size == 0:
        return None
    thr = max(float(threshold_mm), 1e-4)
    counts, edges = np.histogram(r, bins=81, range=(-thr, thr))
    mad = float(mad_sigma(r)) if mad_mm is None else float(mad_mm)
    return {
        "counts": counts,
        "edges_mm": edges,
        "mad_mm": mad,
        "threshold_mm": thr,
        "n_used": int(r.size),
        "n_outside": int(np.count_nonzero(np.abs(r) > thr)),
    }


def _local_idx(n: int, mask: np.ndarray | None) -> np.ndarray:
    return np.arange(n, dtype=np.int32) if mask is None else np.flatnonzero(mask).astype(np.int32)


def plane_uv_data(
    pts: np.ndarray,
    plane_entry: Mapping,
    mask: np.ndarray | None,
    *,
    bin_mm: float,
    vlim_mm: float,
    band_mm: float,
    basis: Mapping | None,
    compute_backend: str,
) -> dict:
    """The u–v residual map of a plane over ``pts[mask]`` (``basis``: keep these u/v axes and centre)."""
    plane = plane_from_json(plane_entry)
    kw = {}
    if basis is not None and basis.get("u") is not None and basis.get("v") is not None:
        kw["u_axis"] = basis["u"]
        kw["v_axis"] = basis["v"]
        if basis.get("center") is not None:
            kw["center"] = basis["center"]
    # Map + hist only; per-point u/v samples are built lazily on selection.
    uv = residual_uv_map(pts, plane, mask=mask, bin_size_mm=bin_mm, return_points=False,
                         compute_backend=compute_backend, **kw)
    lo, hi = uv["extents_uvn"]
    nu, nv = uv.get("bins_uv") or (uv["mean"].shape[0], uv["mean"].shape[1])
    return {
        "uv": {
            "mean": uv["mean"],
            "counts": uv["counts"],
            "u_edges": uv["u_edges"],
            "v_edges": uv["v_edges"],
            "vlim_mm": float(vlim_mm),
            "map_band_mm": float(band_mm),
            "n_used": int(uv["n_used"]),
            "bin_mm": float(bin_mm),
            "bins_uv": (int(nu), int(nv)),
        },
        "uv_basis": {
            "u": np.asarray(uv["u_axis"], dtype=np.float64),
            "v": np.asarray(uv["v_axis"], dtype=np.float64),
            "center": np.asarray(uv["center"], dtype=np.float64),
            "lo": np.asarray(lo, dtype=np.float64),
            "hi": np.asarray(hi, dtype=np.float64),
            "basis": "minrect",
        },
        "uv_local_idx": _local_idx(len(pts), mask),
        "residual_hist": residual_hist_from_r(uv["r"], threshold_mm=float(vlim_mm),
                                              mad_mm=float(plane_entry["mad_sigma_mm"])),
    }


def face_samples(points, entry, local, basis, bin_mm, backend):
    """Project the map points onto the plane's existing axes for a region edit."""
    selected = np.asarray(points[local], dtype=np.float64)
    plane = plane_from_json(entry)
    if basis is not None and basis.get("basis") == "minrect":
        center = np.asarray(basis["center"], dtype=np.float64)
        u = (selected - center) @ np.asarray(basis["u"], dtype=np.float64)
        v = (selected - center) @ np.asarray(basis["v"], dtype=np.float64)
        residuals = plane.signed_distances(selected)
    else:
        projected = residual_uv_map(
            selected, plane, mask=None, bin_size_mm=bin_mm, return_points=True, compute_backend=backend,
        )
        u, v, residuals = projected["u"], projected["v"], projected["r"]
    return {
        "u": np.asarray(u, dtype=np.float32),
        "v": np.asarray(v, dtype=np.float32),
        "r": np.asarray(residuals, dtype=np.float32),
        "local_idx": np.asarray(local, dtype=np.int32),
        "basis": "minrect",
    }


def region_samples(samples, bounds, threshold_mm):
    """Give the fit and histogram the same points within a face rectangle."""
    u_min, u_max, v_min, v_max = bounds
    u, v = samples["u"], samples["v"]
    inside = (u >= u_min) & (u <= u_max) & (v >= v_min) & (v <= v_max)
    indices = np.asarray(samples["local_idx"][inside], dtype=np.int64)
    histogram = residual_hist_from_r(samples["r"][inside], threshold_mm=threshold_mm)
    return indices, histogram
