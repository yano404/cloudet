"""Summarize signed plane residuals within a symmetric height range."""

import numpy as np

from cloudet.core.plane import mad_sigma


def residual_histogram(r: np.ndarray, *, threshold_mm: float, mad_mm: float | None = None) -> dict | None:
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
