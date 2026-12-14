"""Convert investigation wording in the earlier Measure result."""

from cloudet.data.survey.investigations import Investigation


# These strings are part of the earlier file format, independent of current display text.
_INVESTIGATION_MESSAGES = {
    "Review the flagged photo points before excluding or moving them.": Investigation.PHOTO_POINTS,
    "Review the photo assignments and the face boundaries.": Investigation.PHOTO_ASSIGNMENTS,
    "Check the regions and assignments. If the regions differ, split the face with Pick.": Investigation.REGIONS,
    "Open {scan} in Register and check this face's assignment.": Investigation.REGISTER,
    "comparison unavailable": Investigation.UNAVAILABLE,
    "tilt not checked (one source)": Investigation.ONE_SOURCE,
}


def upgrade_survey_result(body):
    """Convert known advice strings to their current investigation code."""
    faces, comparisons = body["faces"], body["comparisons"]
    for face_id, rows in comparisons.items():
        for row, source in zip(rows, faces[face_id]["sources"]):
            scan = source.get("scan")
            advice = row.get("advice", "")
            reason = next((value for wording, value in _INVESTIGATION_MESSAGES.items()
                           if advice == wording.format(scan=scan)), None)
            row["investigation"] = reason.value if reason is not None else None
            if reason is not None:
                row.pop("advice", None)
    return body
