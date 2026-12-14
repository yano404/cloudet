"""Check how Measure describes the recorded fit differences."""

import pytest

from cloudet.gui.measure.finding_text import source_finding
from cloudet.measure.review_sources import ReviewSource
from cloudet.data.survey.investigations import Investigation
from cloudet.measure.source_comparison import PhotoPointComparison, SourceComparison


@pytest.mark.parametrize(("reason", "scan", "wording"), (
    (Investigation.REGIONS, "scan_7", "Regions measured in scan_7 differ from one another."),
    (Investigation.REGISTER, "scan_7", "scan_7 differs from the fitted face."),
    (Investigation.PHOTO_ASSIGNMENTS, None, "Photogrammetry differs from the fitted face."),
    (None, "scan_7", "scan_7 differs from the fitted face."),
))
def test_explains_the_observed_difference(reason, scan, wording):
    """Each kind identifies the quantities that were compared."""
    comparison = SourceComparison("Photogrammetry", position_p=0.02, investigation=reason)

    assert source_finding(ReviewSource(0, scan, comparison)) == wording


def test_counts_only_points_that_differ():
    """A photo warning counts the points below the test threshold."""
    points = (PhotoPointComparison("a", 0.05, 0.01, 0.02), PhotoPointComparison("b", 0.01, 0.04, 0.8))
    comparison = SourceComparison("Photogrammetry", investigation=Investigation.PHOTO_POINTS, points=points)

    assert source_finding(ReviewSource(0, None, comparison)) == "1 photogrammetry point differs from the fitted face."
