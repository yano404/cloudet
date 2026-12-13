"""Translate an overlap comparison into local plots."""

import numpy as np

from cloudet.core.surface_review import ReviewFrame, ReviewGrid, ReviewLabels, ReviewLegend, ReviewSeries, SurfaceReview
from cloudet.register.face_descriptions import height_words
from cloudet.register.face_plot import legend_entries
from cloudet.surfaces.face_sampling import datum_words
from cloudet.register.face_sections import shown_points


SCAN_MAP_HINT = ("scans: where each scan's points are (its pick, or its points on the face), in its "
                 "colour; gaps: how far the scans lie apart in each bin (max − min), or the chosen "
                 "scan's gaps to the others")


def overlap_presentation(face, gaps, scans, transforms, to_world):
    """Describe the comparison, putting the target scan first in the plots."""
    ordered = tuple(gaps[scan] for scan in scans if scan in gaps)
    entries, unseen = legend_entries(face, ordered)
    cylinder = face.surface == "cylinder"
    detail = datum_words(face) + (
        ".\nEach scan's number: the median over the bins of its radial difference minus the median of the other scans' there."
        if cylinder else
        ".\nP is the mean of the scans' own planes, each fitted to its pick and weighted by the range bins it covers. "
        "Each scan's number: the median over the bins of its height minus the median of the other scans' heights there."
    )
    unplaced = tuple(scan for scan in scans if scan not in transforms)
    notices = []
    for title, names in (("not seeing the face", unseen), ("no position (not compared)", unplaced)):
        if names:
            description = tuple(f"{name}: {face.refused[name]}" if name in face.refused else name for name in names)
            notices.append((f"{title}: {len(names)} scan{'s' if len(names) > 1 else ''}", description))
    legend = ReviewLegend(datum_words(face, short=True), detail, tuple(entries), tuple(notices))
    series = []
    for gap in ordered:
        points, kind = shown_points(gap)
        occupied = face.owners.get(gap.scan)
        if occupied is None:
            occupied = np.isfinite(gap.h)
        series.append(ReviewSeries(gap.scan, points, occupied, gap.h, gap.d, f"{kind} points"))
    return SurfaceReview(ReviewFrame(face.origin, face.u, face.v, face.seed, to_world),
                         ReviewGrid(face.bin_mm, face.bins_i, face.bins_j), tuple(series), legend,
                         ReviewLabels(height_words(face), "outside" if cylinder else "nearer", map_hint=SCAN_MAP_HINT))
