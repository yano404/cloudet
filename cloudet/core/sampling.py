"""Draw distinct point indices without copying the source points."""

import numpy as np

from cloudet.core.constants import (
    DENSE_SAMPLE_MARKS_PER_POINT, MAX_DENSE_SAMPLE_MARKS, SPARSE_SAMPLE_DRAW_MARGIN, SPARSE_SAMPLE_RATIO,
)


def sample_indices(population: int, size: int, rng: np.random.Generator, *, sparse_draws: bool = False) -> np.ndarray:
    """Select distinct indices, optionally drawing integers for a sparse sample.

    Retain input order when selecting the complete population.
    """
    size = int(min(size, population))
    if size <= 0:
        return np.empty(0, dtype=np.int64)
    if size >= population:
        return np.arange(population, dtype=np.int64)
    if sparse_draws and size * SPARSE_SAMPLE_RATIO < population:
        return _draw_sparse_indices(population, size, rng)
    return rng.choice(population, size=size, replace=False).astype(np.int64, copy=False)


def _draw_sparse_indices(population, size, rng):
    # Either representation yields the same sorted set before shuffling.
    use_marks = population <= min(MAX_DENSE_SAMPLE_MARKS, size * DENSE_SAMPLE_MARKS_PER_POINT)
    marks = np.zeros(population, dtype=bool) if use_marks else None
    indices = np.empty(0, dtype=np.int64)
    while len(indices) < size:
        missing = size - len(indices)
        count = max(missing * 2, missing + SPARSE_SAMPLE_DRAW_MARGIN)
        drawn = rng.integers(0, population, size=count, dtype=np.int64)
        if marks is None:
            indices = np.unique(np.concatenate([indices, drawn]))
        else:
            marks[drawn] = True
            indices = np.flatnonzero(marks)
    rng.shuffle(indices)
    return indices[:size]
