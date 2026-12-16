"""Translate an overlap comparison into local plots."""

import numpy as np

from cloudet.core.surface_review import ReviewFrame, ReviewGrid, ReviewLabels, ReviewLegend, ReviewLegendEntry, ReviewSeries, SurfaceReview
from cloudet.register.face_descriptions import height_words
from cloudet.surfaces.face_sampling import OverlapFaceSamples, datum_words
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


def legend_entries(face: OverlapFaceSamples, gaps) -> tuple[list[ReviewLegendEntry], list[str]]:
    """The legend for the displayed scans: one row per scan that shares bins with another scan: the
    median of d_s (its height minus the median of the other scans' in each bin), its bins, the predicted
    1σ and how many of it; the detail: what the points are, its pick, and its one-to-one gaps to each
    other scan. Returns (rows, the scans that do not see the face or share no bin)."""
    rows, unseen = [], []
    is_cylinder = face.surface == "cylinder"
    negative_side, positive_side = ("inside", "outside") if is_cylinder else ("behind", "in front")
    for gap in gaps:
        summary = gap.summary
        if "median_um" not in summary:
            unseen.append(gap.scan)
            continue
        side = negative_side if summary["median_um"] < 0 else positive_side
        short = f"{summary['median_um']:+.0f} µm {side} · {summary['n_bins']:,} bins"
        if "times_sigma" in summary:
            short += f" · uncertainty {summary['sigma_with_surface_um']:.0f} µm ({summary['times_sigma']:.1f}σ)"
        if summary.get("points") == "pick":
            region = summary["region"]
            point_source = (f"its own pick of the face ({region['bins']:,} bins, {summary['n_points']:,} points, mad "
                            f"{region['mad_um']:.0f} µm about its own plane)")
        elif is_cylinder:
            point_source = (f"its {summary['n_points']:,} points within ±{face.band_mm:g} mm of the cylinder "
                            "whose local surface faces out from its axis")
        else:
            note = f": {summary['region_note']}" if "region_note" in summary else ""
            point_source = (f"its {summary['n_points']:,} points within ±{face.band_mm:g} mm of P passing the local plane test "
                            f"(no pick of its own{note})")
        uncertainty = (
            f" Predicted 1σ from the poses of {gap.scan} and the scans it is compared with: "
            f"{summary['sigma_um']:.0f} µm, {summary['sigma_with_surface_um']:.0f} µm including surface error; "
            f"the median is {summary['times_sigma']:.1f} times that." if "times_sigma" in summary else ""
        )
        pairs = "".join(f"\n  vs {other_scan}: {pair['median_um']:+.0f} µm in {pair['n_bins']:,} common bins"
                        + (f", 1σ {pair['sigma_with_surface_um']:.0f} µm" if "sigma_with_surface_um" in pair else "")
                        for other_scan, pair in summary.get("pairs", {}).items())
        few = " Few bins: the number is not reliable." if summary["few_bins"] else ""
        if gap.scan in face.plane_tilts:
            tilt_u, tilt_v = face.plane_tilts[gap.scan]
            few += (f" Its own plane against P: {tilt_u:+.2f} mrad about u, {tilt_v:+.2f} mrad about v (P is the mean of the "
                    f"scans' planes; × k in the zoomed view, 1 mrad looks like {np.degrees(np.arctan(0.1)):.0f}° at ×100).")
        brief = " · ".join(f"vs {other_scan} {pair['median_um']:+.0f}" for other_scan, pair in summary.get("pairs", {}).items())
        rows.append(ReviewLegendEntry(
            gap.scan, short,
            (f"{gap.scan}: {summary['median_um']:+.0f} µm {summary['words']}: the median over {summary['n_bins']:,} bins of its radial "
             f"difference minus the median of the other scans' in the same {face.bin_mm:g} mm bin. Its radial "
             f"differences: {point_source}." if is_cylinder else
             f"{gap.scan}: {summary['median_um']:+.0f} µm {summary['words']}: the median over {summary['n_bins']:,} bins of its height "
             f"minus the median of the other scans' heights in the same {face.bin_mm:g} mm bin. Its heights: {point_source}.")
            + f"{uncertainty}{few}\nOne to one (its height minus the other's, the median over their common bins):{pairs}",
            warn=bool(summary["few_bins"]), pairs=brief))
    return rows, unseen
