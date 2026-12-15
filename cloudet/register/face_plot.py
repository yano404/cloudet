"""Write plots for a face comparison."""

from __future__ import annotations

from pathlib import Path
import matplotlib
import numpy as np
from cloudet.core.surface_review import ReviewLegendEntry
from cloudet.core.surface_sections import PointSection, SECTION_BAND_MM, SECTION_SMOOTH_MM as SMOOTH_MM, height_range, thin
from cloudet.data.exports import export_directory, identified_export, json_export, publish_exports
from cloudet.register.face_comparison import (spread_per_bin)
from cloudet.surfaces.face_sampling import (OverlapFaceSamples)
from cloudet.register.face_sections import face_gap_section

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def legend_rows(face: OverlapFaceSamples, gaps) -> list[tuple[str, str, bool]]:
    """(scan, text, warn) per scan: the median of its gaps to the other scans (d_s: its height minus the
    median of the others' in each bin), its bins, the predicted 1σ and how many of it; "does not see
    this face"; "few bins"."""
    rows = []
    for gap in gaps:
        summary = gap.summary
        if "median_um" not in summary:
            rows.append((gap.scan, f"{gap.scan}: {summary.get('note', 'no bin it shares with another scan')}", True))
            continue
        uncertainty = (
            f", predicted 1σ {summary['sigma_with_surface_um']:.0f} µm (including surface error), "
            f"{summary['times_sigma']:.1f}σ" if "times_sigma" in summary else ""
        )
        pairs = "; ".join(
            f"vs {other_scan} {pair['median_um']:+.0f} µm ({pair['n_bins']} bins)"
            for other_scan, pair in summary.get("pairs", {}).items()
        )
        few_bins = bool(summary["few_bins"])
        text = (
            f"{gap.scan}: {summary['median_um']:+.0f} µm {summary['words']} — median of its gaps to the other scans "
            f"({summary['n_bins']:,} bins{uncertainty})" + ("  few bins" if few_bins else "")
            + (f" [{pairs}]" if pairs else "")
        )
        rows.append((gap.scan, text, few_bins))
    return rows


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
            point_source = (f"its {summary['n_points']:,} points within ±3 mm of the cylinder "
                            "whose local surface faces out from its axis")
        else:
            note = f": {summary['region_note']}" if "region_note" in summary else ""
            point_source = (f"its {summary['n_points']:,} points within ±3 mm of P passing the local plane test "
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


def _draw_section(axes, section: PointSection, colours: dict, order, *, rotated: bool, cap: int = 20_000) -> None:
    """The section's points (thinned to ``cap`` per scan for drawing) and each scan's moving median."""
    for name in order:
        if name not in section.points:
            continue
        distances, heights = section.points[name]
        shown = thin(len(distances), cap, name)
        grid, median = section.smooth[name]
        if rotated:
            axes.scatter(heights[shown], distances[shown], s=1.5, c=colours[name], alpha=0.3, lw=0, rasterized=True)
            axes.plot(median, grid, "-", color=colours[name], lw=1.8, label=name)
        else:
            axes.scatter(distances[shown], heights[shown], s=1.5, c=colours[name], alpha=0.3, lw=0, rasterized=True)
            axes.plot(grid, median, "-", color=colours[name], lw=1.8, label=name)


def save_pictures(face: OverlapFaceSamples, gaps, out_dir: str | Path, *, project, colours: dict, along: str = "u", at_mm: float | None = None,
                  band_mm: float = SECTION_BAND_MM, smooth_mm: float = SMOOTH_MM, k: int = 100,
                  stem: str | None = None, shown_points: int = 60_000, inputs=()) -> list[Path]:
    """The pictures of the GUI's Review: the zoomed points (every scan's, S's included, heights × k), the
    projection with the section's band and the section's points along it (sharing the axis), and json.
    ``gaps``: every scan's :class:`Gap`; ``at_mm``: the line's place
    (default: through the pick)."""
    out = export_directory(out_dir, project)
    stem = stem or f"face_{face.scan}"
    gaps = list(gaps)
    if at_mm is None:
        displacement = face.seed - face.origin
        at_mm = float(displacement @ (face.v if along == "u" else face.u))
    section = face_gap_section(face, gaps, along=along, at_mm=at_mm, band_mm=band_mm, smooth_mm=smooth_mm)
    seeing = [g for g in gaps if "median_um" in g.summary]
    legend = legend_rows(face, seeing)  # the scans that do not see the face: counted, not listed
    n_unseen = len(gaps) - len(seeing)
    if n_unseen:
        legend.append(("", f"{n_unseen} other scan{'s' if n_unseen > 1 else ''} shown do{'' if n_unseen > 1 else 'es'} "
                           "not see this face", False))
    gaps = seeing + [g for g in gaps if g not in seeing and len(g.uvh)]
    order = [g.scan for g in gaps]
    zoom_path = out / f"{stem}_zoom.png"
    projection_path = out / f"{stem}_projection.png"
    record_path = out / f"{stem}.json"
    limits = _face_limits(face)
    document = json_export(record_path, "face_gap", {
        "scan": face.scan, "seed": face.seed.tolist(), "origin": face.origin.tolist(), "n": face.n.tolist(),
        "u": face.u.tolist(), "v": face.v.tolist(), "bin_mm": face.bin_mm, "n_points": face.n_points, "mad_um": face.mad_um,
        "beyond_the_range_read": face.beyond, "n_range_bins": int(len(face.bins_i)),
        "scans": {g.scan: g.summary for g in gaps},
        "section": {"along": along, "at_mm": at_mm, "band_mm": band_mm, "smooth_mm": smooth_mm,
                    "n_points": {scan: int(len(distances)) for scan, (distances, _) in section.points.items()},
                    "moving_median_um": {
                        scan: {"s_mm": grid.tolist(), "h_um": [None if not np.isfinite(value) else float(value)
                                                               for value in median]}
                        for scan, (grid, median) in section.smooth.items()
                    }},
    }, inputs=inputs)
    png_header = b"\x89PNG\r\n\x1a\n"
    zoom = identified_export(zoom_path, lambda path: _save_zoom(
        path, gaps, order, section.extent, along, at_mm, limits, colours, k, shown_points, legend,
    ), prefix=png_header, companion=document)
    projection = identified_export(projection_path, lambda path: _save_projection(
        path, face, gaps, order, section, along, at_mm, limits, colours, band_mm, smooth_mm, legend,
    ), prefix=png_header, companion=document)
    return list(publish_exports((zoom, projection, document), project=project, inputs=inputs))


def _face_limits(face):
    """Physical bounds of the face grid in its own axes."""
    size = face.bin_mm
    return (face.bins_i.min() * size, (face.bins_i.max() + 1) * size,
            face.bins_j.min() * size, (face.bins_j.max() + 1) * size)


def _save_zoom(destination, gaps, order, line_extent, along, at_mm, limits, colours, k, shown_points, legend):
    """Draw the displayed points with exaggerated height."""
    lo_u, hi_u, lo_v, hi_v = limits
    line_u, line_v = (line_extent, (at_mm, at_mm)) if along == "u" else ((at_mm, at_mm), line_extent)
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    for g in sorted(gaps, key=lambda g: order.index(g.scan)):
        q = thin(len(g.uvh), shown_points, g.scan)
        if len(q):
            ax.scatter(g.uvh[q, 0], g.uvh[q, 1], g.uvh[q, 2] * k, s=0.3, c=colours[g.scan], depthshade=False,
                       label=f"{g.scan} ({len(q):,} of {len(g.uvh):,} points)", rasterized=True)
    ax.plot(line_u, line_v, (0, 0), "k-", lw=1.5)
    hz = [g.uvh[:, 2] * k for g in gaps if len(g.uvh)]
    hz = np.concatenate(hz) if hz else np.zeros(1)
    zl, zh = np.quantile(hz, [0.002, 0.998])
    ax.set_zlim(zl, zh)
    ax.set_box_aspect((hi_u - lo_u, hi_v - lo_v, max(zh - zl, 0.05 * (hi_u - lo_u))))  # mm on screen, as in the GUI
    ax.set_xlabel("u (mm), right in the view")
    ax.set_ylabel("v (mm), up in the view")
    ax.set_zlabel(f"height × {k} (mm on screen = µm × {k}/1000)")
    ax.set_title(f"×{k}: every scan's points on the face, height from P × {k} (up = nearer to you)\n"
                 + "\n".join(t for _s, t, _w in legend), fontsize=7)
    ax.view_init(elev=10, azim=-80)  # low: the layers lie one above another on the picture
    ax.legend(fontsize=7, loc="upper left", markerscale=10)
    fig.tight_layout()
    fig.savefig(destination, dpi=110)
    plt.close(fig)


def _save_projection(destination, face, gaps, order, sec, along, at_mm, limits, colours, band_mm,
                     smooth_mm, legend):
    """Draw the face and the position and data of its section."""
    lo_u, hi_u, lo_v, hi_v = limits
    b = face.bin_mm
    if along == "u":
        fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 9), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    else:
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 7), sharey=True, gridspec_kw={"width_ratios": [3, 2]})
    spread = spread_per_bin(gaps) * 1e3  # µm: how far the scans' heights lie apart in each bin
    for i0, j0 in zip(face.bins_i, face.bins_j):
        ax0.add_patch(plt.Rectangle((i0 * b, j0 * b), b, b, color="#dddddd", lw=0))
    ok = np.isfinite(spread)
    if ok.any():
        sc = ax0.scatter((face.bins_i[ok] + 0.5) * b, (face.bins_j[ok] + 0.5) * b, c=spread[ok], marker="s",
                         s=max(2.0, 4000.0 / max(len(face.bins_i), 1)), cmap="viridis", lw=0,
                         vmin=0.0, vmax=float(np.nanpercentile(spread[ok], 98)))
        fig.colorbar(sc, ax=ax0, label="max − min of the scans' heights in the bin (µm)", shrink=0.8)
    ax0.set_xlim(lo_u - 10, hi_u + 10)
    ax0.set_ylim(lo_v - 10, hi_v + 10)
    ax0.set_aspect("equal", adjustable="box")  # the limits stay (datalim would widen them past the face)
    (ax0.axhspan if along == "u" else ax0.axvspan)(at_mm - band_mm, at_mm + band_mm, color="k", alpha=0.25, lw=0)
    (ax0.axhline if along == "u" else ax0.axvline)(at_mm, color="k", lw=0.8)
    ax0.plot([0], [0], "k+", ms=10)
    ax0.set_ylabel("v (mm), up in the view")
    if along == "v":
        ax0.set_xlabel("u (mm), right in the view")
    ax0.set_title(f"the face seen as at the pick (grey: the range, the union of the picks; colour: how far the "
                  f"scans lie apart; band: the section ±{band_mm:g} mm)", fontsize=9)
    _draw_section(ax1, sec, colours, order, rotated=along == "v")
    if along == "u":
        ax1.set_xlabel("u (mm), right in the view")
        ax1.set_ylabel("height from the plane (µm), ↑ nearer to you")
    else:
        ax1.set_xlabel("height from the plane (µm), → nearer to you")
    hr = height_range(sec)
    if hr is not None:
        (ax1.set_ylim if along == "u" else ax1.set_xlim)(*hr)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7, title=f"lines: moving median over {smooth_mm:g} mm of the same points", title_fontsize=7)
    where = (f"line v = {at_mm:.1f} mm" if along == "u" else f"line u = {at_mm:.1f} mm") + f" (±{band_mm:g} mm)"
    ax1.set_title(f"every scan's points near the {where}\n" + "\n".join(t for _s, t, _w in legend), fontsize=7)
    fig.tight_layout()
    fig.savefig(destination, dpi=110)
    plt.close(fig)
