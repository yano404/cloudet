"""The data the Face dock draws for a fitted plane or cylinder, as pure functions.

``plane_uv_data`` / ``cylinder_uv_data`` take the group's points and the
display settings and return the slot contents the dock keeps for the entity
(``uv``, ``uv_basis``, ``uv_local_idx``, ``residual_hist``). They read nothing
of the window, so they can run off the UI thread (``UvPanel`` decides when).
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from cloudet.core.plane import mad_sigma
from cloudet.core.residual_maps import residual_cylinder_map, residual_uv_map
from cloudet.data.schema import cylinder_from_json, plane_from_json

__all__ = ["cylinder_uv_data", "plane_uv_data", "residual_hist_from_r"]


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


def cylinder_uv_data(pts: np.ndarray, cyl_entry: Mapping, mask: np.ndarray | None, *, bin_mm: float,
                     vlim_mm: float) -> dict:
    """The unrolled s–z radial residual map of a cylinder over ``pts[mask]``."""
    cyl = cylinder_from_json(cyl_entry)
    sz = residual_cylinder_map(pts, cyl, mask=mask, bin_size_mm=bin_mm, return_points=False)
    mad = float(cyl_entry.get("mad_sigma_mm") or mad_sigma(sz["r"]))
    lo, hi = sz["extents_uvn"]
    ns, nz = sz.get("bins_uv") or (sz["mean"].shape[0], sz["mean"].shape[1])
    return {
        "uv": {
            "mean": sz["mean"],
            "counts": sz["counts"],
            "u_edges": sz["u_edges"],
            "v_edges": sz["v_edges"],
            "vlim_mm": float(vlim_mm),
            "n_used": int(sz["n_used"]),
            "bin_mm": float(bin_mm),
            "bins_uv": (int(ns), int(nz)),
            "kind": "cylinder",
        },
        "uv_basis": {
            "basis": "cylinder_sz",
            "point": np.asarray(sz["center"], dtype=np.float64),
            "direction": np.asarray(sz["direction"], dtype=np.float64),
            "e1": np.asarray(sz["e1"], dtype=np.float64),
            "e2": np.asarray(sz["e2"], dtype=np.float64),
            "radius_mm": float(sz["radius_mm"]),
            "lo": np.asarray(lo, dtype=np.float64),
            "hi": np.asarray(hi, dtype=np.float64),
        },
        "uv_local_idx": _local_idx(len(pts), mask),
        "residual_hist": residual_hist_from_r(sz["r"], threshold_mm=float(vlim_mm), mad_mm=mad),
    }
