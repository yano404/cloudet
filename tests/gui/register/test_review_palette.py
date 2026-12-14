"""Check the common mapping from signed distances to colours."""

import numpy as np

from cloudet.gui.common.appearance import difference_colormap


def test_zero_separates_blue_from_red():
    negative, centre, positive = difference_colormap().map(np.array([0.0, 0.5, 1.0]), mode="float")[:, :3]

    assert negative[2] > negative[0]
    assert positive[0] > positive[2]
    assert np.ptp(centre) < 0.03
