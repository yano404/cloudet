"""A pick through parallel sheets yields a plane per sheet."""

import numpy as np

from cloudet.mark.plane_fitting import separate_planes
from cloudet.mark.plane_state import PlaneRegion


def test_parallel_sheets_have_disjoint_ids():
    """Parallel sheets have disjoint plane indices."""
    xy = np.indices((81, 81)).reshape(2, -1).T * 0.5
    random = np.random.default_rng(3)
    points = np.vstack([np.column_stack((xy, height + random.normal(0, 0.01, len(xy))))
                        for height in (0, 1.2)])
    region = PlaneRegion(0, "p0", np.arange(len(points)), coarse_plane=[0, 0, 1, 0])
    planes = separate_planes(points, region, ransac_backend="seeded_cpu", compute_backend="numpy")
    assert len(planes) == 2
    (first, first_fit), (second, second_fit) = planes
    assert not np.intersect1d(first, second).size
    assert not (first_fit["circles"] or second_fit["circles"])
    np.testing.assert_allclose(sorted(abs(fit["plane"]["d"]) for _, fit in planes), [0, 1.2], atol=0.002)
