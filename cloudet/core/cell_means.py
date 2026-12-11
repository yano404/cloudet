"""Aggregate columns whose samples have already been assigned to grid cells."""

from collections.abc import Sequence

import numpy as np


def cell_means(indices: np.ndarray, columns: Sequence[np.ndarray], *, minimum_count: int,
               cell_count: int = 0, pairwise: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return means and point counts of populated cells in cell index order.

    Use per-cell NumPy reductions when pairwise summation is needed. Weighted
    bin counts otherwise accumulate each column directly in sample order.
    """
    indices = np.asarray(indices).reshape(-1)
    counts = np.bincount(indices, minlength=cell_count)
    cells = np.flatnonzero(counts >= minimum_count)
    sizes = counts[cells]
    if pairwise:
        means = [[float(column[indices == cell].mean()) for cell in cells] for column in columns]
    else:
        means = [np.bincount(indices, weights=column, minlength=len(counts))[cells] / sizes
                 for column in columns]
    return np.column_stack(means), sizes
