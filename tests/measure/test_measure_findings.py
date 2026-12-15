"""Report individual disagreements, repeated offsets and residual patches."""

import numpy as np
import pytest

from cloudet.data.rules import RuleValues
from cloudet.measure.face_residuals import FaceResiduals
from cloudet.measure.inspection import InspectionIssue, IssueKind, group_scan_issues, residual_patches, scan_issues
from cloudet.measure.measure_records import RecordedSurvey
from cloudet.measure.survey_solution import SurveySolution


@pytest.mark.parametrize("difference,p,flagged", [(0.12, .01, True), (0.10, .01, False), (0.2, .05, False)])
def test_scan_offset_needs_both_thresholds(difference, p, flagged):
    """Scan offset requires both thresholds."""
    result = RecordedSurvey(SurveySolution("solution", None), {
        "faces": {"face": {"sources": [{"scan": "scan"}]}},
        "comparisons": {"face": [{"label": "scan", "position_p": p, "difference_mm": difference,
                                  "investigation": None}]},
    }, ())

    assert bool(scan_issues(result, "face", RuleValues())) is flagged


def test_repeated_offsets_flag_registration():
    """Repeated scan offsets form one registration issue."""
    issues = tuple(InspectionIssue(IssueKind.SCAN, (face,), "scan", .18, .01) for face in ("top", "left", "right"))

    issue, = group_scan_issues(issues, 3)

    assert issue.kind is IssueKind.REPEATED
    assert issue.faces == ("top", "left", "right")


def test_single_disagreement_stays_on_face():
    finding = InspectionIssue(IssueKind.SCAN, ("top",), "scan", .18, .01)

    assert group_scan_issues((finding,), 1) == (finding,)


def test_disconnected_bins_are_not_a_patch():
    """Disconnected bins do not make a patch."""
    values = np.zeros((10, 10))
    values[2:5, 2:4] = 0.07
    values[0, 0] = 0.11
    edges = np.arange(11)
    residuals = FaceResiduals(values, edges, edges, 50., {}, {}, True, values.ravel())

    patch, = residual_patches(residuals, RuleValues())

    assert patch.fraction == 0.06
    assert patch.contains(np.array([[2.5, 2.5], [0.5, 0.5]])).tolist() == [True, False]
