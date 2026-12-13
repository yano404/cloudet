"""Match dense and sparse cell aggregation without changing sums or order."""

import numpy as np
import pytest

from cloudet.core.cell_means import cell_means, planar_cell_indices


@pytest.mark.parametrize("distance", [10., 1.e12], ids=["compact", "sparse"])
def test_cells_keep_lexicographic_means(distance):
    coordinates = np.array([[distance, 5.], [-2., 0.], [0., -2.], [distance, 5.],
                            [-2., 0.], [5., distance], [-2., 0.]])
    heights = np.array([3., 7., 4., -4., 2., 1., -3.])
    _, previous = np.unique(np.floor(coordinates).astype(np.int64), axis=0, return_inverse=True)

    indices = planar_cell_indices(coordinates, 1.)

    expected = cell_means(previous, (*coordinates.T, heights), minimum_count=2)
    actual = cell_means(indices, (*coordinates.T, heights), minimum_count=2)
    for values, reference in zip(actual, expected):
        np.testing.assert_array_equal(values, reference)
