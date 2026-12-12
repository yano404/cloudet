"""Write plots for a face comparison."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from cloudet.register.constants import SECTION_BAND_MM, SECTION_SMOOTH_MM as SMOOTH_MM
from cloudet.register.face_comparison import (spread_per_bin)
from cloudet.register.face_sampling import (Face)
from cloudet.register.face_sections import (PointSection, height_range, point_section, thin)


def legend_rows(face: Face, gaps) -> list[tuple[str, str, bool]]:
    """(scan, text, warn) per scan: the median of its gaps to the other scans (d_s: its height minus the
    median of the others' in each bin), its bins, the predicted 1σ and how many of it; "does not see
    this face"; "few bins"."""
    rows = []
    for g in gaps:
        s = g.summary
        if "median_um" not in s:
            rows.append((g.scan, f"{g.scan}: {s.get('note', 'no bin it shares with another scan')}", True))
            continue
        sig = (f", predicted 1σ {s['sigma_with_surface_um']:.0f} µm (including surface error), {s['times_sigma']:.1f}σ"
               if "times_sigma" in s else "")
        pairs = "; ".join(f"vs {t} {q['median_um']:+.0f} µm ({q['n_bins']} bins)" for t, q in s.get("pairs", {}).items())
        rows.append((g.scan, f"{g.scan}: {s['median_um']:+.0f} µm {s['words']} — median of its gaps to the other scans "
                             f"({s['n_bins']:,} bins{sig}){'  few bins' if s['few_bins'] else ''}"
                             + (f" [{pairs}]" if pairs else ""), bool(s["few_bins"])))
    return rows


@dataclass(frozen=True)
class LegendEntry:
    """One legend row: ``short`` is what the row says, ``detail`` the rest (shown on hovering)."""

    scan: str
    short: str
    detail: str
    warn: bool = False
    pairs: str = ""  # its one-to-one gaps to the other scans, short ("vs scan_2 −146 · vs scan_3 −125")
    label: str = ""


def legend_entries(face: Face, gaps) -> tuple[list[LegendEntry], list[str]]:
    """The legend for the displayed scans: one row per scan that shares bins with another scan: the
    median of d_s (its height minus the median of the other scans' in each bin), its bins, the predicted
    1σ and how many of it; the detail: what the points are, its pick, and its one-to-one gaps to each
    other scan. Returns (rows, the scans that do not see the face or share no bin)."""
    rows, unseen = [], []
    for g in gaps:
        s = g.summary
        if "median_um" not in s:
            unseen.append(g.scan)
            continue
        cyl = face.surface == "cylinder"
        side = ("inside" if s["median_um"] < 0 else "outside") if cyl else ("behind" if s["median_um"] < 0 else "in front")
        short = f"{s['median_um']:+.0f} µm {side} · {s['n_bins']:,} bins"
        if "times_sigma" in s:
            short += f" · 1σ {s['sigma_with_surface_um']:.0f} µm ({s['times_sigma']:.1f}σ)"
        pts = (f"its own pick of the face ({s['region']['bins']:,} bins, {s['n_points']:,} points, mad "
               f"{s['region']['mad_um']:.0f} µm about its own plane)" if s.get("points") == "pick" else
               (f"its {s['n_points']:,} points within ±3 mm of the cylinder whose local surface faces out from its axis"
                if cyl else
                f"its {s['n_points']:,} points within ±3 mm of P passing the local plane test (no pick of its own"
                + (f": {s['region_note']}" if "region_note" in s else "") + ")"))
        sig = (f" Predicted 1σ from the poses of {g.scan} and the scans it is compared with: {s['sigma_um']:.0f} µm, "
               f"{s['sigma_with_surface_um']:.0f} µm including surface error; the median is {s['times_sigma']:.1f} times that."
               if "times_sigma" in s else "")
        pairs = "".join(f"\n  vs {t}: {q['median_um']:+.0f} µm in {q['n_bins']:,} common bins"
                        + (f", 1σ {q['sigma_with_surface_um']:.0f} µm" if "sigma_with_surface_um" in q else "")
                        for t, q in s.get("pairs", {}).items())
        few = " Few bins: the number is not reliable." if s["few_bins"] else ""
        if g.scan in face.plane_tilts:
            tu, tv = face.plane_tilts[g.scan]
            few += (f" Its own plane against P: {tu:+.2f} mrad about u, {tv:+.2f} mrad about v (P is the mean of the "
                    f"scans' planes; × k in the zoomed view, 1 mrad looks like {np.degrees(np.arctan(0.1)):.0f}° at ×100).")
        brief = " · ".join(f"vs {t} {q['median_um']:+.0f}" for t, q in s.get("pairs", {}).items())
        rows.append(LegendEntry(
            g.scan, short,
            (f"{g.scan}: {s['median_um']:+.0f} µm {s['words']}: the median over {s['n_bins']:,} bins of its radial "
             f"difference minus the median of the other scans' in the same {face.bin_mm:g} mm bin. Its radial "
             f"differences: {pts}." if cyl else
             f"{g.scan}: {s['median_um']:+.0f} µm {s['words']}: the median over {s['n_bins']:,} bins of its height "
             f"minus the median of the other scans' heights in the same {face.bin_mm:g} mm bin. Its heights: {pts}.")
            + f"{sig}{few}\nOne to one (its height minus the other's, the median over their common bins):{pairs}",
            warn=bool(s["few_bins"]), pairs=brief))
    return rows, unseen


def _draw_section(ax, sec: PointSection, colours: dict, order, *, rotated: bool, cap: int = 20_000) -> None:
    """The section's points (thinned to ``cap`` per scan for drawing) and each scan's moving median."""
    for name in order:
        if name not in sec.points:
            continue
        ss, hh = sec.points[name]
        k = thin(len(ss), cap, name)
        gs, gm = sec.smooth[name]
        if rotated:
            ax.scatter(hh[k], ss[k], s=1.5, c=colours[name], alpha=0.3, lw=0, rasterized=True)
            ax.plot(gm, gs, "-", color=colours[name], lw=1.8, label=name)
        else:
            ax.scatter(ss[k], hh[k], s=1.5, c=colours[name], alpha=0.3, lw=0, rasterized=True)
            ax.plot(gs, gm, "-", color=colours[name], lw=1.8, label=name)


def save_pictures(face: Face, gaps, out_dir: str | Path, *, project, colours: dict, along: str = "u", at_mm: float | None = None,
                  band_mm: float = SECTION_BAND_MM, smooth_mm: float = SMOOTH_MM, k: int = 100,
                  stem: str | None = None, shown_points: int = 60_000, inputs=()) -> list[Path]:
    """The pictures of the GUI's Review: the zoomed points (every scan's, S's included, heights × k), the
    projection with the section's band and the section's points along it (sharing the axis), and json.
    ``gaps``: every scan's :class:`Gap`; ``at_mm``: the line's place
    (default: through the pick)."""
    import matplotlib

    from cloudet.data.exports import export_directory, identified_export, json_export, publish_exports

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = export_directory(out_dir, project)
    stem = stem or f"face_{face.scan}"
    gaps = list(gaps)
    if at_mm is None:
        r = face.seed - face.origin
        at_mm = float(r @ (face.v if along == "u" else face.u))
    sec = point_section(face, gaps, along=along, at_mm=at_mm, band_mm=band_mm, smooth_mm=smooth_mm)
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
                    "n_points": {s: int(len(v[0])) for s, v in sec.points.items()},
                    "moving_median_um": {s: {"s_mm": v[0].tolist(), "h_um": [None if not np.isfinite(x) else float(x)
                                                                             for x in v[1]]}
                                         for s, v in sec.smooth.items()}},
    }, inputs=inputs)
    png_header = b"\x89PNG\r\n\x1a\n"
    zoom = identified_export(zoom_path, lambda path: _save_zoom(
        plt, path, gaps, order, sec.extent, along, at_mm, limits, colours, k, shown_points, legend,
    ), prefix=png_header, companion=document)
    projection = identified_export(projection_path, lambda path: _save_projection(
        plt, path, face, gaps, order, sec, along, at_mm, limits, colours, band_mm, smooth_mm, legend,
    ), prefix=png_header, companion=document)
    return list(publish_exports((zoom, projection, document), project=project, inputs=inputs))


def _face_limits(face):
    """Physical bounds of the face grid in its own axes."""
    size = face.bin_mm
    return (face.bins_i.min() * size, (face.bins_i.max() + 1) * size,
            face.bins_j.min() * size, (face.bins_j.max() + 1) * size)


def _save_zoom(plt, destination, gaps, order, line_extent, along, at_mm, limits, colours, k, shown_points, legend):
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


def _save_projection(plt, destination, face, gaps, order, sec, along, at_mm, limits, colours, band_mm,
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
