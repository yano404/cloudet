"""Photogrammetry stickers fitted in Cloudet as marker observations.

Each scan has its own Cloudet project (one point cloud, ``groups/*.json``);
sticker circles are fitted there as circular features (plane group → u–v
map → Fit marker on a rim selection or from a click (rim fits), or Detect on face;
Φ = sticker diameter). A circle's name is the marker label: the same sticker
should get the same name in every scan.

:func:`sticker_observations` reads the circles of one project into plain
:class:`StickerCircle` records (no project paths);
:func:`merge_stickers` puts the records of several scans into a
:class:`MarkerSet` (class ``sticker``), naming unnamed circles by position.

A sticker's marker point is the **top of its silver dot**, the point
photogrammetry measures (it does not correct for the target's thickness):
the fitted centre on the local face around the sticker plus the dot's
measured height above that face (:func:`marker_point`, measured by
:func:`measure_marker_point` into the circle's ``dot`` record). A circle
without it is not exported (:func:`dot_warnings` says why).

Matching by position assumes the scans' exported frames already agree to a
few mm (true for clouds exported in the survey's world frame); circles of
different scans closer than ``match_mm`` are the same sticker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np

from cloudet.core.circle import _uv_basis, marker_circle_stats, marker_dot, rim_fit_finish, scan_line_coverage
from cloudet.core.circular_feature import CircularFeatureParams, FeatureFrame, fit_circular_feature
from cloudet.project.schema import circle_from_json, circle_to_json, plane_from_json
from cloudet.project.store import load_group_docs
from cloudet.registration.markers import MarkerSet, Observation

__all__ = [
    "RIM_MAX_MOVE_MM",
    "RimRefit",
    "measure_scan_markers",
    "rim_circle_entry",
    "rim_fit_from_detect",
    "with_rim_quality",
    "rim_check_warnings",
    "rim_check",
    "SPARSE_LINES_WARNING",
    "RING_OUTLIERS_WARNING",
    "NO_DETECT_WARNING",
    "DETECT_DISAGREE_WARNING",
    "DETECT_DISAGREE_MM",
    "FEW_DOT_POINTS",
    "FEW_DOT_WARNING",
    "MATCH_MM",
    "NO_DOT_WARNING",
    "NO_FACE_WARNING",
    "NOT_MEASURED_WARNING",
    "PARTIAL_RING_WARNING",
    "QUICK_FIT_WARNING",
    "RIM_FINISH_FAILED_WARNING",
    "RIM_REFIT_FAILED_WARNING",
    "RIM_FIT_REASONS",
    "ROUGH_FACE_WARNING",
    "StickerCircle",
    "TILTED_FACE_WARNING",
    "StickerMerge",
    "circles_from_docs",
    "dot_warnings",
    "height_normal",
    "is_marker_circle",
    "is_quick_fit",
    "marker_point",
    "detect_marker_point",
    "measure_marker_point",
    "merge_stickers",
    "select_features",
    "sticker_observations",
]

STICKER_CLASS = "sticker"
# Circles of different scans closer than this are one sticker (merge_stickers);
# within one scan, a rim fit this close replaces a quick fit (multiscan.sticker_table).
MATCH_MM = 3.0
QUICK_FIT_WARNING = ("centre from Detect only: not exported (Measure marker points refits it on its rim; "
                     "or fit it by hand with Fit marker)")
RIM_REFIT_FAILED_WARNING = "{why}: fit it by hand with Fit marker (not exported)"
RIM_FINISH_FAILED_WARNING = "{why}: fit it by hand again (not exported)"
# A rim fit started at Detect's centre that moves farther than this (mm, in
# the face) has landed on another edge (a step, another part): not used.
RIM_MAX_MOVE_MM = 1.0
# The rim fit's threshold (as Fit marker: cloudet.ui.constants.FIT_MAX_THRESHOLD_MM).
RIM_THRESHOLD_MM = 0.5


# Fewer silver-dot points than this: the dot height is less certain (warned).
FEW_DOT_POINTS = 30
NOT_MEASURED_WARNING = (
    "marker point not measured on the local face (made before that): Measure marker points "
    "in the open scan; not exported"
)
NO_FACE_WARNING = "too few points around the sticker to fit its local face: no marker point, not exported"
TILTED_FACE_WARNING = (
    "the face around the sticker is more than 60° off the circle (not its face): no marker point, not exported"
)
NO_DOT_WARNING = "no points on the silver dot: no marker point, not exported"
FEW_DOT_WARNING = "only {n} points on the silver dot: its height is less certain"
PARTIAL_RING_WARNING = "points around the sticker cover less than half of it: local face less certain"
ROUGH_FACE_WARNING = "face around the sticker not flat (rms {rms:.2f} mm): local face less certain"
# More of the ring off its plane than this: a step or another part next to the sticker.
RING_OUTLIER_FRAC = 0.1
RING_OUTLIERS_WARNING = (
    "{f:.0%} of the ring around the sticker is off its plane (a step or another part nearby): "
    "local face less certain"
)
# Rim fits: the rim centre and an independent one (Detect's step classification
# on the same points) further apart than this are warned. The in-face position
# of a sticker shifts by 0.2-0.4 mm between scans (how the laser sees the step
# edge), so less is not a sign of a bad fit.
DETECT_DISAGREE_MM = 0.3
DETECT_DISAGREE_WARNING = "rim centre {d:.2f} mm from the step-classification centre: check the fit"
NO_DETECT_WARNING = "no step-classification centre for this rim fit (no clear raised disc): check the fit"
# A gap between scan lines wider than this within R of the centre: the
# position across the lines is poorly measured.
SPARSE_LINES_MM = 0.8
SPARSE_LINES_WARNING = "scan lines up to {gap:.1f} mm apart over the sticker: centre across them less certain"


def marker_point(c: Mapping) -> tuple[float, float, float] | None:
    """The point photogrammetry measures on a saved circle: the top of its silver dot.

    ``face_xyz + height_mm · normal`` of the circle's ``dot`` record
    (:func:`cloudet.core.circle.marker_dot`). ``None`` when the circle has no
    record (made before it) or the face or the dot could not be measured:
    nothing else stands in for it. The black-print height
    (``normal_offset_mm``) is a quality value only.
    """
    dot = c.get("dot")
    if not dot or dot.get("face_xyz") is None or dot.get("height_mm") is None:
        return None
    p = np.asarray(dot["face_xyz"], dtype=np.float64) + float(dot["height_mm"]) * np.asarray(dot["normal"])
    return (float(p[0]), float(p[1]), float(p[2]))


def detect_marker_point(c: Mapping, max_move_mm: float | None = None) -> tuple[float, float, float] | None:
    """The marker point with Detect's centre (:func:`rim_check`'s independent
    centre) instead of the rim fit's: :func:`marker_point` moved in the face
    by the difference of the two centres (the local face and the dot's height
    are the same). None without a marker point, without Detect's centre, or
    when Detect's centre is more than ``max_move_mm`` (default
    :data:`RIM_MAX_MOVE_MM`, the rim fit's own limit) from the rim fit's in
    the face: then it is another edge's, not this sticker's."""
    top = marker_point(c)
    centre = (c.get("rim_check") or {}).get("detect_center")
    if top is None or centre is None:
        return None
    n = np.asarray(c["dot"]["normal"], dtype=np.float64)
    d = np.asarray(centre, dtype=np.float64) - np.asarray(c["center"], dtype=np.float64)
    d = d - (d @ n) * n
    if float(np.linalg.norm(d)) > (RIM_MAX_MOVE_MM if max_move_mm is None else float(max_move_mm)):
        return None
    p = np.asarray(top) + d
    return (float(p[0]), float(p[1]), float(p[2]))


def dot_warnings(c: Mapping) -> list[str]:
    """Why a circle has no marker point, or why its point is less certain."""
    dot = c.get("dot")
    if not dot:
        return [NOT_MEASURED_WARNING]
    # The measurement says why it could not measure (core.circle.marker_dot "reason").
    if dot.get("face_xyz") is None:
        return [TILTED_FACE_WARNING if dot.get("reason") == "face_tilted" else NO_FACE_WARNING]
    if dot.get("height_mm") is None:
        return [NO_DOT_WARNING]
    out = []
    if int(dot.get("n_dot") or 0) < FEW_DOT_POINTS:
        out.append(FEW_DOT_WARNING.format(n=int(dot.get("n_dot") or 0)))
    if float(dot.get("ring_coverage") or 0.0) < 0.5:
        out.append(PARTIAL_RING_WARNING)
    rms = dot.get("ring_rms_mm")
    if rms is not None and float(rms) > 0.2:
        out.append(ROUGH_FACE_WARNING.format(rms=float(rms)))
    frac = dot.get("ring_outlier_frac")
    if frac is not None and float(frac) > RING_OUTLIER_FRAC:
        out.append(RING_OUTLIERS_WARNING.format(f=float(frac)))
    return out


def rim_check(c: Mapping, group_points: np.ndarray, group_order: np.ndarray, features=None) -> dict:
    """Quality of a rim fit beyond its own residuals, from its group's points.

    ``group_order``: the points' indices in the cloud file (scan lines).
    Scan-line coverage (:func:`cloudet.core.circle.scan_line_coverage`) and an
    independent centre: Detect's step classification
    (:func:`cloudet.core.circular_feature.fit_circular_feature`, settings
    ``features``) started at the rim centre, on either side of the face;
    ``detect_center`` is its centre, ``detect_offset_mm`` its in-face
    distance from the rim centre and ``detect`` its metrics (mismatch,
    coverage, …), all ``None`` when it finds no raised disc.
    """
    circle = circle_from_json(dict(c))
    out = scan_line_coverage(group_points, group_order, circle)
    p = features or CircularFeatureParams()
    u, v = _uv_basis(circle.normal)
    best = None
    for side in (1.0, -1.0):
        frame = FeatureFrame.from_axes(circle.center, u, side * v, side * circle.normal)
        fit = fit_circular_feature(group_points, frame, (0.0, 0.0), circle.diameter_mm, p, from_click=False)
        if fit is not None and (best is None or len(fit.warnings) < len(best.warnings)):
            best = fit
    out["detect"] = None if best is None else best.metrics()
    out["detect_offset_mm"] = None
    out["detect_center"] = None
    if best is not None:
        out["detect_center"] = [float(x) for x in best.circle.center]
        d = np.asarray(best.circle.center) - circle.center
        out["detect_offset_mm"] = float(np.linalg.norm(d - (d @ circle.normal) * circle.normal))
    return out


def with_rim_quality(quality: Mapping | None, chk: Mapping) -> dict:
    """A rim fit's ``feature_quality`` with the independent fit's mismatch and
    coverages (``None`` without one), not placeholders."""
    det = chk.get("detect") or {}
    return {**dict(quality or {}), **{k: det.get(k) for k in ("mismatch", "feature_coverage", "ring_coverage")}}


def rim_circle_entry(cir_res, group_points: np.ndarray, local, *, plane_index: int, how: str,
                     group_indices, features=None, warnings=(), up_normal=None) -> dict:
    """The record of a rim fit (``how``: one of :data:`RIM_FIT_REASONS`) of a
    circle of a group: the fit, the black-print height and centre σ, the
    marker point (``dot``) and the rim checks. Fit marker, Detect and Measure
    marker points all store rim fits through this one function (no name: it
    is given when stored). ``up_normal``: the side of the face the sticker is
    on (Detect's), when not the circle's normal side: heights are measured along it."""
    local = np.asarray(local, dtype=np.int64)
    marker = marker_circle_stats(group_points[local], cir_res.circle, cir_res.inlier_mask, height_points=group_points)
    h, csig = marker["normal_offset_mm"], marker["center_sigma_mm"]
    flipped = up_normal is not None and float(np.dot(cir_res.circle.normal, up_normal)) < 0
    if flipped and h is not None:
        h = -h  # the circle keeps its own normal; its sticker is on the other side
    entry = {
        **circle_to_json(cir_res.circle),
        "n_points": int(cir_res.n_inliers),
        "status": cir_res.status,
        # circular_feature: Markers export; how: a rim fit
        "reasons": list(cir_res.reasons or []) + ["circular_feature", how],
        "mad_sigma_mm": cir_res.stats_inliers.get("mad_sigma"),
        "threshold_mm": cir_res.threshold,
        "inlier_local": local[np.flatnonzero(cir_res.inlier_mask)].astype(np.int64),
        "support_plane_index": int(plane_index),
        "n_selected": int(len(local)),
        "center_sigma_mm": csig,
        "normal_offset_mm": h,
        "feature_quality": {"feature_height_mm": h, "center_sigma_mm": csig, "warnings": list(warnings)},
    }
    if up_normal is not None:
        entry["feature_normal"] = [float(x) for x in np.asarray(up_normal) / np.linalg.norm(up_normal)]
    entry["dot"] = measure_marker_point(entry, group_points)
    chk = rim_check(entry, group_points, np.asarray(group_indices), features=features)
    entry["rim_check"] = chk
    entry["feature_quality"] = with_rim_quality(entry["feature_quality"], chk)
    return entry


@dataclass(frozen=True)
class RimRefit:
    """A rim fit started at Detect's centre: ``entry`` (see
    :func:`rim_circle_entry`), or None and ``failed`` (why); ``moved_mm``:
    how far its centre moved in the face."""

    entry: dict | None
    moved_mm: float | None
    failed: str | None = None


def rim_fit_from_detect(group_points: np.ndarray, plane, center, diameter_mm: float, *, plane_index: int,
                        group_indices, features=None, max_move_mm: float = RIM_MAX_MOVE_MM,
                        threshold: float = RIM_THRESHOLD_MM, up_normal=None) -> RimRefit:
    """The rim fit of a sticker Detect found: the finish every rim fit ends
    with (:func:`cloudet.core.circle.rim_fit_finish`, a narrow band about the
    radius) started at Detect's centre, which is within ~0.3 mm (no wide
    bands: on a dense flat face they let the circle slide). One that still
    moves more than ``max_move_mm`` in the face has not held to this
    sticker's edge: not used. ``up_normal``: the side of the face Detect
    found the sticker on (its heights are measured along it)."""
    try:
        cir_res, sel, _rounds = rim_fit_finish(group_points, plane, diameter_mm,
                                               np.asarray(center, dtype=np.float64), threshold=threshold)
    except ValueError as e:
        return RimRefit(None, None, f"no rim fit around Detect's circle ({e})")
    n = np.asarray(plane.normal, dtype=np.float64)
    d = np.asarray(cir_res.circle.center, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    moved = float(np.linalg.norm(d - (d @ n) * n))
    if moved > max_move_mm:
        return RimRefit(None, moved, f"the rim fit moved {moved:.2f} mm from Detect's centre "
                                     f"(more than {max_move_mm:g} mm: it did not hold to this sticker's edge)")
    entry = rim_circle_entry(cir_res, group_points, sel, plane_index=plane_index, how="rim_detect",
                             group_indices=group_indices, features=features, up_normal=up_normal)
    entry["rim_refit"] = {"moved_mm": round(moved, 6)}
    return RimRefit(entry, moved)


def measure_scan_markers(groups, points: np.ndarray, features=None,
                         max_move_mm: float = RIM_MAX_MOVE_MM) -> tuple[list, list[str]]:
    """What Measure marker points changes in one scan (its cloud ``points``).

    ``groups``: model groups (``id``, ``name``, ``indices``, ``entities``).
    A circle whose centre is Detect's is refitted on its rim, started there
    (:func:`rim_fit_from_detect`; name and index kept); one whose rim fit
    fails keeps Detect's centre and records why (``rim_refit``: not
    exported). Every circular feature gets its ``dot``; rim fits also their
    ``rim_check`` and the ``feature_quality`` it gives. Returns ``(edits,
    unmeasurable)``: ``(group id, circle index, changed fields)`` for the
    circles whose record would change, and ``group/name`` of those left
    without a marker point.
    """
    from cloudet.project.model import thaw

    edits, unmeasurable = [], []
    for g in groups:
        feats = [(k, thaw(c)) for k, c in enumerate(g.entities("circle"))
                 if "circular_feature" in (c.get("reasons") or ())]
        if not feats:
            continue
        pts = points[g.indices]
        planes = {int(pl.get("plane_index", 0)): pl for pl in g.entities("plane")}
        for k, c in feats:
            how = next((r for r in (c.get("reasons") or []) if r in RIM_FIT_REASONS), None)
            pk = int(c.get("support_plane_index", 0))
            if how is not None and pk in planes:  # a rim fit: the finish every rim fit ends with
                plane = plane_from_json(dict(planes[pk]))
                try:
                    res, band, _rounds = rim_fit_finish(pts, plane, float(c.get("diameter_mm", 20.32)),
                                                        np.asarray(c["center"], dtype=np.float64), threshold=RIM_THRESHOLD_MM)
                    d = np.asarray(res.circle.center) - np.asarray(c["center"], dtype=np.float64)
                    n = np.asarray(plane.normal, dtype=np.float64)
                    moved = float(np.linalg.norm(d - (d @ n) * n))
                    failed = None if moved <= max_move_mm else (
                        f"the narrow-band rim fit moved {moved:.2f} mm from this centre (more than {max_move_mm:g} mm)")
                except ValueError as e:
                    res, moved, failed = None, None, f"no narrow-band rim fit ({e})"
                if failed is None:
                    entry = rim_circle_entry(res, pts, band, plane_index=pk, how=how, group_indices=g.indices,
                                             features=features, up_normal=c.get("feature_normal"))
                    # finished already (moved by nothing): keep how far it moved it then, so measuring
                    # again edits nothing; a failure then is not this result's
                    if moved >= 1e-3:
                        entry["rim_finish"] = {"moved_mm": round(moved, 6)}
                    elif "rim_finish" in c:
                        entry["rim_finish"] = None if (c["rim_finish"] or {}).get("failed") else c["rim_finish"]
                    for key in ("rim_refit", "feature_normal"):
                        if key in c and key not in entry:
                            entry[key] = c[key]
                    keep = {key: c[key] for key in ("name", "name_auto", "circle_index") if key in c}
                    new = {**entry, **keep}
                else:
                    new = {"dot": measure_marker_point(c, pts), "rim_finish": {"failed": failed, "moved_mm": moved}}
                changes = {key: val for key, val in new.items() if not _same(val, c.get(key))}
                if marker_point({**c, **new}) is None:
                    unmeasurable.append(f"{g.name}/{c.get('name', k)}")
                if changes:
                    edits.append((g.id, int(c.get("circle_index", k)), changes))
                continue
            if is_quick_fit(c) and int(c.get("support_plane_index", 0)) in planes:
                refit = rim_fit_from_detect(
                    pts, plane_from_json(dict(planes[int(c.get("support_plane_index", 0))])), c["center"],
                    float(c.get("diameter_mm", 20.32)), plane_index=int(c.get("support_plane_index", 0)),
                    group_indices=g.indices, features=features, max_move_mm=max_move_mm,
                    up_normal=height_normal(c))
                if refit.entry is not None:
                    keep = {key: c[key] for key in ("name", "name_auto", "circle_index") if key in c}
                    new = {**refit.entry, **keep}
                    changes = {key: val for key, val in new.items() if not _same(val, c.get(key))}
                    if marker_point(new) is None:
                        unmeasurable.append(f"{g.name}/{c.get('name', k)}")
                    edits.append((g.id, int(c.get("circle_index", k)), changes))
                    continue
                c = {**c, "rim_refit": {"failed": refit.failed, "moved_mm": refit.moved_mm}}
            new = {"dot": measure_marker_point(c, pts)}
            if "rim_refit" in c and is_quick_fit(c):
                new["rim_refit"] = c["rim_refit"]
            if marker_point(new) is None:
                unmeasurable.append(f"{g.name}/{c.get('name', k)}")
            if not is_quick_fit(c):
                new["rim_check"] = rim_check(c, pts, g.indices, features=features)
                new["feature_quality"] = with_rim_quality(c.get("feature_quality"), new["rim_check"])
            original = next(e for kk, e in feats if kk == k)
            changes = {key: val for key, val in new.items() if not _same(val, original.get(key))}
            if changes:
                edits.append((g.id, int(c.get("circle_index", k)), changes))
    return edits, unmeasurable


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.array_equal(a, b)
    return a == b


def rim_check_warnings(c: Mapping) -> list[str]:
    """Warnings from a rim fit's :func:`rim_check` record (none without one)."""
    chk = c.get("rim_check")
    if not chk:
        return []
    out = []
    if chk.get("detect") is None:
        out.append(NO_DETECT_WARNING)
    elif chk["detect_offset_mm"] >= DETECT_DISAGREE_MM:
        out.append(DETECT_DISAGREE_WARNING.format(d=chk["detect_offset_mm"]))
    gap = chk.get("line_gap_mm")
    if gap is not None and gap > SPARSE_LINES_MM:
        out.append(SPARSE_LINES_WARNING.format(gap=gap))
    return out


def measure_marker_point(c: Mapping, group_points: np.ndarray, **settings) -> dict:
    """The ``dot`` record of a saved circle measured on its group's points.

    The circle's fit is kept as it is; the local face's normal is turned to
    the side of :func:`height_normal`. ``settings`` go to
    :func:`cloudet.core.circle.marker_dot` (``ring``, ``dot_radius_mm``, …).
    """
    return marker_dot(group_points, circle_from_json(dict(c)), up=np.asarray(height_normal(c)), **settings)


def height_normal(c: Mapping) -> tuple[float, float, float]:
    """Unit normal a saved circle's heights are measured along (the side of its sticker).

    ``feature_normal`` when present (Detect: the side it found the sticker
    on), else the saved ``normal`` as written (not :class:`Circle`'s
    re-oriented one).
    """
    n = np.asarray(c.get("feature_normal") or c["normal"], dtype=np.float64)
    n = n / np.linalg.norm(n)
    return (float(n[0]), float(n[1]), float(n[2]))


# Reasons of a rim fit (Fit marker on a selection, or from a click): precise.
RIM_FIT_REASONS = frozenset({"uv_selection", "rim_click", "rim_detect"})


def is_quick_fit(c: dict) -> bool:
    """A circular feature whose centre is Detect's (or the removed Click to
    fit's), not the rim fit's (:data:`RIM_FIT_REASONS`: Fit marker on a
    selection, from a click, or started at Detect's centre).

    Every exported centre comes from the one method, the rim fit (the two
    methods differ by 0.1–0.3 mm, as much as the stickers' noise, and the
    photogrammetry must see one definition): such a circle is not exported
    until Measure marker points refits it, or it is fitted by hand.
    """
    reasons = c.get("reasons") or []
    return "circular_feature" in reasons and not RIM_FIT_REASONS.intersection(reasons)


@dataclass(frozen=True)
class StickerCircle:
    """One fitted marker circle of one scan; ``name`` is ``None`` when unnamed."""

    scan: str
    name: str | None
    center: tuple[float, float, float]
    normal: tuple[float, float, float]
    offset_mm: float | None  # h_dot
    fit_sigma_mm: float | None
    source: str  # "<group name>/cir<index>"
    face_xyz: tuple[float, float, float] | None = None
    offset_n: int | None = None
    offset_sigma_mm: float | None = None
    center_detect: tuple[float, float, float] | None = None  # the marker point with Detect's centre


@dataclass
class StickerMerge:
    markers: MarkerSet
    rows: list[dict] = field(default_factory=list)  # one per sticker: name, scans, spread_mm, auto
    # what changes the export or can break the adjustment (asked before export)
    warnings: list[str] = field(default_factory=list)
    names: dict[tuple[str, str], str] = field(default_factory=dict)  # (scan, source) -> sticker name
    # what each row's Status says too (quick fits, quality warnings): counted, not asked about
    notes: list[str] = field(default_factory=list)


# A sticker observation set not used is kept so by a re-export while its
# circle gives the same point (to this distance, mm; markers.json keeps 1e-9).
SAME_POINT_MM = 1e-6


def _kept_unused(o: Observation) -> bool:
    """Set not used by a decision about this measurement, not because its file
    is older or its fields disagree (those are replaced by the export)."""
    return o.kind == STICKER_CLASS and not o.use and o.has_dot_point() and o.dot_point_error() is None


def sticker_observations(
    cloudet_project: str | Path,
    scan: str,
    *,
    select: Callable[[dict], bool] | None = None,
) -> list[StickerCircle]:
    """Circles saved in a Cloudet project, as sticker circles of ``scan``.

    ``select(circle_json)`` keeps only the circles used for registration
    (default: all); see :func:`select_features`. Names given automatically in
    Cloudet (``name_auto``, e.g. S001 from feature detection) are per project,
    so they are dropped here and matched by position instead.
    """
    return circles_from_docs(load_group_docs(cloudet_project), scan, select=select)


def circles_from_docs(
    docs: list[dict],
    scan: str,
    *,
    select: Callable[[dict], bool] | None = None,
) -> list[StickerCircle]:
    """:func:`sticker_observations` on group documents already in memory.

    ``docs`` need ``name`` (or ``group_id``) and ``fit.circles`` as saved in
    ``groups/group_*.json``. ``center`` is the :func:`marker_point`; circles
    without one are left out.
    """
    out = []
    for doc in docs:
        gname = str(doc.get("name", f"G{doc['group_id']}"))
        for c in (doc.get("fit") or {}).get("circles") or []:
            if select is not None and not select(c):
                continue
            top = marker_point(c)
            if top is None:
                continue
            name = c.get("name")
            name = name.strip() if isinstance(name, str) and name.strip() else None
            ci = int(c.get("circle_index", 0))
            label = f"{gname}/cir{ci}"
            if c.get("name_auto"):
                name = None
            dot = c["dot"]
            out.append(
                StickerCircle(
                    scan=scan,
                    name=name,
                    center=top,
                    normal=tuple(float(x) for x in dot["normal"]),
                    offset_mm=float(dot["height_mm"]),
                    fit_sigma_mm=_opt_float(c.get("center_sigma_mm")),
                    source=label,
                    face_xyz=tuple(float(x) for x in dot["face_xyz"]),
                    offset_n=int(dot["n_dot"]),
                    offset_sigma_mm=_opt_float(dot.get("height_sigma_mm")),
                    center_detect=detect_marker_point(c),
                )
            )
    return out


def is_marker_circle(c: dict) -> bool:
    """A circle fitted as a marker (Fit marker on a rim, Detect on face), not
    any other circle of the scan."""
    return "circular_feature" in (c.get("reasons") or [])


def select_features(
    diameter_mm: float | None = None,
    *,
    tol_mm: float = 0.05,
    include_warned: bool = False,
) -> Callable[[dict], bool]:
    """Selector for circles from circular-feature fits (optionally of one Φ).

    Circles with quality warnings are skipped unless ``include_warned``.
    """

    def keep(c: dict) -> bool:
        if not is_marker_circle(c):
            return False
        if not include_warned and c.get("status") not in (None, "ok"):
            return False
        if diameter_mm is not None and abs(float(c.get("diameter_mm", 0.0)) - diameter_mm) > tol_mm:
            return False
        return True

    return keep


def _opt_float(v) -> float | None:
    return None if v is None else float(v)


def _previous_names(
    circles: list[StickerCircle],
    names: list[str | None],
    previous: list[Observation],
    P: np.ndarray,
    match_mm: float,
) -> tuple[list[str | None], list[str | None]]:
    """``(names, was)``: ``was`` is each circle's name in the previous export
    (its scan's sticker at the same point, within ``match_mm``), and unnamed
    circles keep it, so names stay stable from one export to the next. A
    name given by hand that is a previous name means that sticker (names win
    over positions): the previous owner keeps it too. Circles of different
    scans at one point (within ``match_mm``) are one sticker: when they kept
    different names, the one given by hand near them, else the smallest, is
    used. Every change from ``was`` is warned by :func:`merge_stickers`."""
    out, was = list(names), []
    for i, c in enumerate(circles):
        cand = [(float(np.linalg.norm(np.asarray(o.xyz) - P[i])), o.marker) for o in previous if o.scan == c.scan]
        cand = [x for x in cand if x[0] <= match_mm]
        was.append(min(cand)[1] if cand else None)
        if out[i] is None:
            out[i] = was[i]
    for i in [i for i in range(len(circles)) if names[i] is None and out[i] is not None]:
        near = [j for j in range(len(circles)) if circles[j].scan != circles[i].scan
                and out[j] is not None and np.linalg.norm(P[j] - P[i]) <= match_mm]
        by_hand = sorted({names[j] for j in near if names[j] is not None})
        others = by_hand or sorted({out[j] for j in near} | {out[i]})
        if others and others[0] != out[i]:
            out[i] = others[0]
    return out, was


def merge_stickers(
    circles: list[StickerCircle],
    existing: MarkerSet | None = None,
    *,
    sigma_mm: float = 0.05,
    match_mm: float = MATCH_MM,
    warn_mm: float = 15.0,
    prefix: str = "S",
    scans: Iterable[str] | None = None,
) -> StickerMerge:
    """Sticker observations of ``circles`` added to ``existing``.

    Sticker observations already in ``existing`` for the scans in ``circles``
    (and for ``scans``, so a scan whose circles were all removed loses its
    old stickers too) are replaced; everything else (cones, other scans) is
    kept. Unnamed
    circles keep the name of ``existing``'s sticker of their scan at the same
    point (:func:`_previous_names`), else get the name of a circle of another
    scan within ``match_mm`` (a named one if there is one), else a new
    ``<prefix>NNN`` that no sticker of ``existing`` had. ``sigma_mm``
    is the a-priori noise per coordinate; the adjustment re-estimates it
    for the class (variance components). The noise along the sticker's
    normal and in its face is a setting of the adjustment
    (``RegistrationParams.sticker_sigma_*``), not written here.

    Names always win over positions: circles with the same name are one
    sticker however far apart (with a warning beyond ``match_mm``), and
    position matching only names circles that have no name. Frames of scans
    far apart in the survey chain can disagree by more than ``match_mm``, so
    an unnamed circle that gets a new name although another scan has a
    circle within ``warn_mm`` is reported: name both to match them.

    A sticker observation of ``existing`` set not used (``use: false``,
    why in its note) stays so, with its note, while a circle of the same scan
    gives the same point; otherwise that decision is dropped, with a warning.
    Stickers read as not used only because they are older are replaced.

    ``rows`` lists every sticker (scans that see it, largest distance
    between its centers); ``names`` gives each circle's sticker name by
    ``(scan, source)``; ``warnings`` flags a name used twice in one scan,
    two circles of one scan within ``match_mm`` (one sticker fitted twice),
    a name whose centers are more than ``match_mm`` apart, an unnamed circle
    near two different names, and the ``warn_mm`` case above.
    """
    replaced = {c.scan for c in circles} | set(scans or ())
    kept = [] if existing is None else [
        o for o in existing.observations if not (o.kind == STICKER_CLASS and o.scan in replaced)
    ]
    unused = [] if existing is None else [
        o for o in existing.observations if o.scan in replaced and _kept_unused(o)
    ]
    explicit = {c.name for c in circles if c.name}
    previous = [] if existing is None else [
        o for o in existing.observations if o.kind == STICKER_CLASS and o.scan in replaced
    ]
    # A name once written is not given to another sticker (photogrammetry
    # pairs and decisions refer to it), even when its circles are gone.
    used_names = {o.marker for o in kept} | explicit | {o.marker for o in previous}
    warnings: list[str] = []

    names: list[str | None] = [c.name for c in circles]
    auto = [n is None for n in names]
    warned: set[frozenset[int]] = set()
    P = np.array([c.center for c in circles], dtype=np.float64).reshape(-1, 3)
    names, was = _previous_names(circles, names, previous, P, match_mm)
    for i in range(len(circles)):
        if names[i] is not None:
            continue
        near = [
            j for j in range(len(circles))
            if j != i and circles[j].scan != circles[i].scan
            and np.linalg.norm(P[j] - P[i]) <= match_mm
        ]
        named = sorted({names[j] for j in near if names[j] is not None and not auto[j]})
        if len(named) > 1:
            warnings.append(
                f"{circles[i].scan} {circles[i].source}: near {', '.join(named)}; named {named[0]}"
            )
        if named:
            names[i] = named[0]
            continue
        group = [j for j in near if names[j] is not None]
        if group:
            names[i] = names[group[0]]
            continue
        k = 1
        while f"{prefix}{k:03d}" in used_names:
            k += 1
        names[i] = f"{prefix}{k:03d}"
        used_names.add(names[i])
        maybe = [
            j for j in range(len(circles))
            if circles[j].scan != circles[i].scan
            and match_mm < np.linalg.norm(P[j] - P[i]) <= warn_mm
        ]
        if maybe:
            j = min(maybe, key=lambda j: np.linalg.norm(P[j] - P[i]))
            if frozenset((i, j)) in warned:
                continue
            warned.add(frozenset((i, j)))
            warnings.append(
                f"{circles[i].scan} {circles[i].source} (new name {names[i]}): "
                f"{circles[j].scan} {circles[j].source} is {np.linalg.norm(P[j] - P[i]):.1f} mm away; "
                "if it is the same sticker, give both the same name"
            )

    for i in range(len(circles)):
        for j in range(i + 1, len(circles)):
            if circles[i].scan == circles[j].scan and np.linalg.norm(P[j] - P[i]) <= match_mm:
                warnings.append(
                    f"{circles[i].scan}: {circles[i].source} and {circles[j].source} are "
                    f"{np.linalg.norm(P[j] - P[i]):.2f} mm apart (one sticker fitted twice? delete one)"
                )

    # one place says every name that changed since the previous export, however it changed
    for i, c in enumerate(circles):
        if was[i] is not None and names[i] != was[i]:
            warnings.append(f"{c.scan} {c.source}: was {was[i]}, now {names[i]}")

    new = []
    by_name: dict[str, list[int]] = {}
    still_unused: set[int] = set()
    for i, c in enumerate(circles):
        by_name.setdefault(names[i], []).append(i)
        was = next((k for k, o in enumerate(unused) if o.scan == c.scan
                    and max(abs(a - b) for a, b in zip(o.xyz, c.center)) <= SAME_POINT_MM), None)
        if was is not None:
            still_unused.add(was)
            warnings.append(f"{c.scan} {c.source} {names[i]}: kept not used ({unused[was].note})")
        new.append(
            Observation(
                scan=c.scan,
                marker=names[i],
                xyz=c.center,
                use=was is None,
                sigma_mm=sigma_mm,
                note=c.source if was is None else unused[was].note,
                kind=STICKER_CLASS,
                normal=c.normal,
                offset_mm=c.offset_mm,
                fit_sigma_mm=c.fit_sigma_mm,
                face_xyz=c.face_xyz,
                offset_n=c.offset_n,
                offset_sigma_mm=c.offset_sigma_mm,
                xyz_detect=c.center_detect,
            )
        )

    rows = []
    for name, idx in by_name.items():
        seen = [circles[i].scan for i in idx]
        dup = sorted({s for s in seen if seen.count(s) > 1})
        if dup:
            warnings.append(f"{name}: used more than once in {', '.join(dup)}")
        Q = P[idx]
        spread = float(np.max(np.linalg.norm(Q[:, None] - Q[None], axis=-1))) if len(idx) > 1 else 0.0
        if spread > match_mm:
            warnings.append(f"{name}: centers {spread:.2f} mm apart across scans (wrong name?)")
        rows.append(
            {"name": name, "scans": sorted(set(seen)), "spread_mm": spread, "auto": any(auto[i] for i in idx)}
        )
    rows.sort(key=lambda r: r["name"])
    sigma_default = None if existing is None else existing.sigma_mm
    for k, o in enumerate(unused):
        if k not in still_unused:
            warnings.append(
                f"{o.scan} {o.marker}: was not used ({o.note}); no circle of this export gives the "
                "same point any more (measured again or removed), so it is no longer set not used"
            )
    return StickerMerge(MarkerSet(kept + new, sigma_mm=sigma_default), rows, warnings,
                        {(c.scan, c.source): names[i] for i, c in enumerate(circles)})
