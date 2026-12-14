"""Describe measured discrepancies using the same terms throughout Measure."""

from cloudet.core.text import counted
from cloudet.data.survey.investigations import Investigation


def scan_difference(scan, reference):
    """Identify the scan and what it was compared with."""
    return f"{scan} differs from {reference}"


def source_finding(source):
    """Describe what the fit found, using only the recorded comparison."""
    comparison = source.comparison
    points = sum(point.disagrees for point in comparison.points)
    if points:
        verb = "differs" if points == 1 else "differ"
        return f"{counted(points, 'photogrammetry point')} {verb} from the fitted face."
    if source.investigation is Investigation.REGIONS:
        return f"Regions measured in {source.scan} differ from one another."
    label = source.scan or comparison.label
    return f"{scan_difference(label, 'the fitted face')}."
