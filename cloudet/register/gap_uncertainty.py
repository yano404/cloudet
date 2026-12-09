"""Weights for the pose uncertainty of gaps to a median reference."""

import numpy as np


def median_reference_weights(heights: np.ndarray) -> np.ndarray:
    """Average each scan's share of the median across bins.

    Each middle value contributes half. When heights tie, divide the
    contribution equally among the scans with that height.
    """
    counts = np.isfinite(heights).sum(axis=0)
    ranked = np.sort(heights, axis=0)
    columns = np.arange(heights.shape[1])
    lower = ranked[(counts - 1) // 2, columns]
    upper = ranked[counts // 2, columns]
    lower_members = heights == lower
    upper_members = heights == upper
    shares = (lower_members / lower_members.sum(axis=0) + upper_members / upper_members.sum(axis=0)) / 2
    return shares.mean(axis=1)
