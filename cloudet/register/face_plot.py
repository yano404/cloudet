"""Write plots for a face comparison."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

from cloudet.core.surface_sections import PointSection, SECTION_BAND_MM, SECTION_SMOOTH_MM as SMOOTH_MM, height_range, thin
from cloudet.data.exports import export_directory, identified_export, json_export, publish_exports
from cloudet.register.face_comparison import Gap, spread_per_bin
from cloudet.register.face_sections import face_gap_section
from cloudet.surfaces.face_sampling import OverlapFaceSamples

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class _FaceLimits:
    """The two in-plane extents shared by the projection and zoom."""

    u_min: float
    u_max: float
    v_min: float
    v_max: float


@dataclass(frozen=True)
class _FacePlot:
    """Share face geometry and presentation between the two exported figures."""

    face: OverlapFaceSamples
    gaps: list[Gap]
    section: PointSection
    along: str
    at_mm: float
    limits: _FaceLimits
    colours: dict
    legend: list[tuple[str, str, bool]]

    @property
    def scans_in_draw_order(self) -> list[str]:
        """List the scans in the drawing and legend order."""
        return [gap.scan for gap in self.gaps]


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
    zoom_path = out / f"{stem}_zoom.png"
    projection_path = out / f"{stem}_projection.png"
    record_path = out / f"{stem}.json"
    plot = _FacePlot(
        face=face, gaps=gaps, section=section, along=along, at_mm=at_mm,
        limits=_face_limits(face), colours=colours, legend=legend,
    )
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
    zoom = identified_export(zoom_path, lambda path: _save_zoom(path, plot, k, shown_points),
                             prefix=png_header, companion=document)
    projection = identified_export(projection_path, lambda path: _save_projection(path, plot, band_mm, smooth_mm),
                                   prefix=png_header, companion=document)
    return list(publish_exports((zoom, projection, document), project=project, inputs=inputs))


def _face_limits(face) -> _FaceLimits:
    """Physical bounds of the face grid in its own axes."""
    size = face.bin_mm
    return _FaceLimits(
        u_min=face.bins_i.min() * size,
        u_max=(face.bins_i.max() + 1) * size,
        v_min=face.bins_j.min() * size,
        v_max=(face.bins_j.max() + 1) * size,
    )


def _save_zoom(destination, plot: _FacePlot, height_scale: int, point_limit: int):
    """Draw the displayed points with exaggerated height."""
    line_extent = plot.section.extent
    line_at = (plot.at_mm, plot.at_mm)
    line_u, line_v = (line_extent, line_at) if plot.along == "u" else (line_at, line_extent)
    figure = plt.figure(figsize=(9, 7))
    axes = figure.add_subplot(projection="3d")
    order = plot.scans_in_draw_order
    for gap in sorted(plot.gaps, key=lambda gap: order.index(gap.scan)):
        shown = thin(len(gap.uvh), point_limit, gap.scan)
        if len(shown):
            axes.scatter(gap.uvh[shown, 0], gap.uvh[shown, 1], gap.uvh[shown, 2] * height_scale,
                         s=0.3, c=plot.colours[gap.scan], depthshade=False,
                         label=f"{gap.scan} ({len(shown):,} of {len(gap.uvh):,} points)", rasterized=True)
    axes.plot(line_u, line_v, (0, 0), "k-", lw=1.5)
    scaled_heights = [gap.uvh[:, 2] * height_scale for gap in plot.gaps if len(gap.uvh)]
    heights = np.concatenate(scaled_heights) if scaled_heights else np.zeros(1)
    bottom, top = np.quantile(heights, [0.002, 0.998])
    axes.set_zlim(bottom, top)
    u_width = plot.limits.u_max - plot.limits.u_min
    v_height = plot.limits.v_max - plot.limits.v_min
    axes.set_box_aspect((u_width, v_height, max(top - bottom, 0.05 * u_width)))
    axes.set_xlabel("u (mm), right in the view")
    axes.set_ylabel("v (mm), up in the view")
    axes.set_zlabel(f"height × {height_scale} (mm on screen = µm × {height_scale}/1000)")
    axes.set_title(f"×{height_scale}: every scan's points on the face, height from P × {height_scale} (up = nearer to you)\n"
                   + "\n".join(text for _, text, _ in plot.legend), fontsize=7)
    axes.view_init(elev=10, azim=-80)
    axes.legend(fontsize=7, loc="upper left", markerscale=10)
    figure.tight_layout()
    figure.savefig(destination, dpi=110)
    plt.close(figure)


def _save_projection(destination, plot: _FacePlot, band_mm: float, smooth_mm: float):
    """Draw the face and the position and data of its section."""
    face = plot.face
    along, at_mm = plot.along, plot.at_mm
    limits = plot.limits
    bin_size = face.bin_mm
    if along == "u":
        figure, (face_axes, section_axes) = plt.subplots(2, 1, figsize=(10, 9), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    else:
        figure, (face_axes, section_axes) = plt.subplots(1, 2, figsize=(13, 7), sharey=True, gridspec_kw={"width_ratios": [3, 2]})
    spread = spread_per_bin(plot.gaps) * 1e3  # µm: how far the scans' heights lie apart in each bin
    for i0, j0 in zip(face.bins_i, face.bins_j):
        face_axes.add_patch(plt.Rectangle((i0 * bin_size, j0 * bin_size), bin_size, bin_size, color="#dddddd", lw=0))
    finite_bins = np.isfinite(spread)
    if finite_bins.any():
        spread_colours = face_axes.scatter((face.bins_i[finite_bins] + 0.5) * bin_size, (face.bins_j[finite_bins] + 0.5) * bin_size, c=spread[finite_bins], marker="s",
                         s=max(2.0, 4000.0 / max(len(face.bins_i), 1)), cmap="viridis", lw=0,
                         vmin=0.0, vmax=float(np.nanpercentile(spread[finite_bins], 98)))
        figure.colorbar(spread_colours, ax=face_axes, label="max − min of the scans' heights in the bin (µm)", shrink=0.8)
    face_axes.set_xlim(limits.u_min - 10, limits.u_max + 10)
    face_axes.set_ylim(limits.v_min - 10, limits.v_max + 10)
    face_axes.set_aspect("equal", adjustable="box")  # the limits stay (datalim would widen them past the face)
    (face_axes.axhspan if along == "u" else face_axes.axvspan)(at_mm - band_mm, at_mm + band_mm, color="k", alpha=0.25, lw=0)
    (face_axes.axhline if along == "u" else face_axes.axvline)(at_mm, color="k", lw=0.8)
    face_axes.plot([0], [0], "k+", ms=10)
    face_axes.set_ylabel("v (mm), up in the view")
    if along == "v":
        face_axes.set_xlabel("u (mm), right in the view")
    face_axes.set_title(f"the face seen as at the pick (grey: the range, the union of the picks; colour: how far the "
                  f"scans lie apart; band: the section ±{band_mm:g} mm)", fontsize=9)
    _draw_section(section_axes, plot.section, plot.colours, plot.scans_in_draw_order, rotated=along == "v")
    if along == "u":
        section_axes.set_xlabel("u (mm), right in the view")
        section_axes.set_ylabel("height from the plane (µm), ↑ nearer to you")
    else:
        section_axes.set_xlabel("height from the plane (µm), → nearer to you")
    height_limits = height_range(plot.section)
    if height_limits is not None:
        (section_axes.set_ylim if along == "u" else section_axes.set_xlim)(*height_limits)
    section_axes.grid(alpha=0.3)
    section_axes.legend(fontsize=7, title=f"lines: moving median over {smooth_mm:g} mm of the same points", title_fontsize=7)
    where = (f"line v = {at_mm:.1f} mm" if along == "u" else f"line u = {at_mm:.1f} mm") + f" (±{band_mm:g} mm)"
    section_axes.set_title(f"every scan's points near the {where}\n"
                  + "\n".join(text for _, text, _ in plot.legend), fontsize=7)
    figure.tight_layout()
    figure.savefig(destination, dpi=110)
    plt.close(figure)
