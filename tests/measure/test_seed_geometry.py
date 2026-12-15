"""Explain when the photogrammetry points cannot determine a start plane."""

import pytest

from cloudet.measure.photogrammetry_seed import photogrammetry_seed


@pytest.mark.parametrize("points,message", [
    ([], "no photogrammetry points"),
    ([(0, 0, 0), (1, 0, 0)], "fewer than 3 points"),
    ([(0, 0, 0), (1, 0, 0), (2, 0, 0)], "points in a line"),
])
def test_weak_photo_points_explain_refusal(points, message):
    """Weak photogrammetry has a specific reason."""
    with pytest.raises(ValueError, match=message):
        photogrammetry_seed(points)
