"""Provide the saved source comparisons with their scan identities."""

from dataclasses import dataclass

from cloudet.data.object_faces import SourceIdentity
from cloudet.data.survey.investigations import Investigation
from cloudet.measure.source_comparison import PhotoPointComparison, SourceComparison


@dataclass(frozen=True)
class ReviewSource:
    """One compared scan source or the combined photogrammetry source."""

    index: int
    scan: str | None
    comparison: SourceComparison
    members: tuple[SourceIdentity, ...] = ()

    @property
    def investigation(self):
        """The saved comparison's reason, when one was recorded."""
        return self.comparison.investigation


def review_sources(record, face_id):
    """Read comparisons from a current result without recalculating uncertainties."""
    if record is None or not record.is_current:
        return ()
    face = record.body["faces"].get(face_id, {})
    scans = face.get("sources", ())
    compared = record.body["comparisons"].get(face_id, ())
    sources = []
    for index, (source, values) in enumerate(zip(scans, compared)):
        points = tuple(PhotoPointComparison(point["name"], point["difference_mm"], point["sigma_mm"], point.get("p"))
                       for point in values.get("points", ()))
        row = SourceComparison(
            label=values["label"], difference_mm=values.get("difference_mm"), sigma_mm=values.get("sigma_mm"),
            position_p=values.get("position_p"), tilt_mrad=values.get("tilt_mrad"),
            tilt_sigma_mrad=values.get("tilt_sigma_mrad"), tilt_p=values.get("tilt_p"),
            investigation=Investigation(values["investigation"]) if values["investigation"] else None,
            points=points,
        )
        scan = source.get("scan")
        members = tuple(SourceIdentity(member["kind"], member["scan"], member.get("plane_id"))
                        for member in source.get("fit_members", ()))
        sources.append(ReviewSource(index, scan, row, members))
    return tuple(sources)
