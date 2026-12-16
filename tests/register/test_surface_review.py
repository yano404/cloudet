"""Respect the map's allocation limit for a wide, sparsely measured surface."""

import numpy as np

from cloudet.core.constants import MAX_SURFACE_MAP_BINS
from cloudet.core.surface_review import ReviewGrid
from cloudet.measure.review_projection import _heights


def test_sparse_points_use_wider_cells():
    """Widely separated points use wider cells."""
    positions = np.array([[-400_000., 1.], [0., 0.], [600_000., 900_000.]])

    grid = ReviewGrid.containing(positions, 6.25)

    assert max(np.ptp(grid.bins_i), np.ptp(grid.bins_j)) + 1 <= MAX_SURFACE_MAP_BINS
    assert len(grid.bins_i) == len(positions)


def test_ordinary_faces_keep_cell_pitch():
    """Ordinary faces keep the requested cells."""
    positions = np.array([[-12.51, 1.], [0., 0.], [6.25, 19.]])

    grid = ReviewGrid.containing(positions, 6.25)

    assert grid.bin_mm == 6.25
    np.testing.assert_array_equal(np.column_stack((grid.bins_i, grid.bins_j)), [[-3, 0], [0, 0], [1, 3]])


def test_review_heights_follow_the_original_bin_row_and_do_not_fill_a_hole():
    grid = ReviewGrid(5., np.array([1, -1, -1]), np.array([1, -1, 1]))
    points = np.array([[5., 5., .12], [5.1, 5.1, .16], [-.1, -.1, -.20], [0., 5., 100.]])

    height, = _heights([(None, None, points)], grid)

    np.testing.assert_allclose(height, [.14, -.20, np.nan])
