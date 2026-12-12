"""Sticker measurements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
import numpy as np
from cloudet.mark.constants import FEW_DOT_POINTS, RIM_MAX_MOVE_MM, SPARSE_LINES_MM
from cloudet.data.constants import STICKER_CENTRE_WARNING_MM as DETECT_DISAGREE_MM
from cloudet.core.circle import (
    plane_uv_basis,
    marker_circle_stats,
    marker_dot,
    rim_fit_finish,
    scan_line_coverage,
)
from cloudet.core.circle_feature import CircleFeatureParams, FeatureFrame, fit_circle_feature
from cloudet.core.constants import FIT_MAX_THRESHOLD_MM as RIM_THRESHOLD_MM
from cloudet.data.schema import circle_from_json, circle_to_json, plane_from_json
from cloudet.mark.group_state import thaw


RIM_FINISH_FAILED_WARNING = "{why}: fit it by hand again (not exported)"
NONFINITE_RIM_MOVE = "the fitted rim centre displacement is not finite"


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


RING_OUTLIER_FRAC = 0.1


RING_OUTLIERS_WARNING = (
    "{f:.0%} of the ring around the sticker is off its plane (a step or another part nearby): "
    "local face less certain"
)


DETECT_DISAGREE_WARNING = "rim centre {d:.2f} mm from the step-classification centre: check the fit"


NO_DETECT_WARNING = "no step-classification centre for this rim fit (no clear raised disc): check the fit"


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
    (:func:`cloudet.core.circle_feature.fit_circle_feature`, settings
    ``features``) started at the rim centre, on either side of the face;
    ``detect_center`` is its centre, ``detect_offset_mm`` its in-face
    distance from the rim centre and ``detect`` its metrics (mismatch,
    coverage, …), all ``None`` when it finds no raised disc.
    """
    circle = circle_from_json(dict(c))
    out = scan_line_coverage(group_points, group_order, circle)
    p = features or CircleFeatureParams()
    u, v = plane_uv_basis(circle.normal)
    best = None
    for side in (1.0, -1.0):
        frame = FeatureFrame.from_axes(circle.center, u, side * v, side * circle.normal)
        fit = fit_circle_feature(group_points, frame, (0.0, 0.0), circle.diameter_mm, p, from_click=False)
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


def _rim_displacement_mm(fitted_center, start_center, face_normal) -> float | None:
    """Measure the movement in the face, or return None for an invalid fit."""
    normal = np.asarray(face_normal, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        displacement = np.asarray(fitted_center, dtype=np.float64) - np.asarray(start_center, dtype=np.float64)
        moved = float(np.linalg.norm(displacement - (displacement @ normal) * normal))
    return moved if np.isfinite(moved) else None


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
    moved = _rim_displacement_mm(cir_res.circle.center, center, plane.normal)
    if moved is None:
        return RimRefit(None, None, NONFINITE_RIM_MOVE)
    if not moved <= max_move_mm:
        return RimRefit(None, moved, f"the rim fit moved {moved:.2f} mm from Detect's centre "
                                     f"(more than {max_move_mm:g} mm: it did not hold to this sticker's edge)")
    entry = rim_circle_entry(cir_res, group_points, sel, plane_index=plane_index, how="rim_detect",
                             group_indices=group_indices, features=features, up_normal=up_normal)
    entry["rim_refit"] = {"moved_mm": round(moved, 6)}
    return RimRefit(entry, moved)


def _finish_saved_rim(circle, points, group_indices, plane_index, plane, how, features, max_move_mm):
    """Refit the narrow rim and preserve the existing marker identity."""
    try:
        result, band, _ = rim_fit_finish(
            points, plane, float(circle.get("diameter_mm", 20.32)),
            np.asarray(circle["center"], dtype=np.float64), threshold=RIM_THRESHOLD_MM)
    except ValueError as error:
        moved, failure = None, f"no narrow-band rim fit ({error})"
    else:
        moved = _rim_displacement_mm(result.circle.center, circle["center"], plane.normal)
        if moved is None:
            failure = NONFINITE_RIM_MOVE
        elif not moved <= max_move_mm:
            failure = f"the narrow-band rim fit moved {moved:.2f} mm from this centre (more than {max_move_mm:g} mm)"
        else:
            failure = None
    if failure is not None:
        return {
            "dot": measure_marker_point(circle, points),
            "rim_finish": {"failed": failure, "moved_mm": moved},
        }

    entry = rim_circle_entry(result, points, band, plane_index=plane_index, how=how,
                             group_indices=group_indices, features=features,
                             up_normal=circle.get("feature_normal"))
    # Keep the previous displacement after an idempotent refit.
    if moved >= 1e-3:
        entry["rim_finish"] = {"moved_mm": round(moved, 6)}
    elif "rim_finish" in circle:
        prior = circle["rim_finish"]
        entry["rim_finish"] = None if (prior or {}).get("failed") else prior
    for field in ("rim_refit", "feature_normal"):
        if field in circle and field not in entry:
            entry[field] = circle[field]
    entry.update({field: circle[field] for field in ("name", "name_auto", "circle_index") if field in circle})
    return entry


def measure_scan_markers(groups, points: np.ndarray, features=None,
                         max_move_mm: float = RIM_MAX_MOVE_MM) -> tuple[list, list[str]]:
    """Return changed circle fields and names with no measurable marker point.

    Rims end with the same narrow-band fit used on detection so an
    unchanged marker keeps its coordinates and its export status.
    """
    edits, unmeasurable = [], []
    for group in groups:
        circles = [(index, thaw(circle)) for index, circle in enumerate(group.entities("circle"))
                   if "circular_feature" in (circle.get("reasons") or ())]
        if not circles:
            continue
        group_points = points[group.indices]
        planes = {int(plane.get("plane_index", 0)): plane for plane in group.entities("plane")}
        for index, circle in circles:
            how = next((reason for reason in (circle.get("reasons") or []) if reason in RIM_FIT_REASONS), None)
            plane_index = int(circle.get("support_plane_index", 0))
            if how is not None and plane_index in planes:
                plane = plane_from_json(dict(planes[plane_index]))
                fields = _finish_saved_rim(circle, group_points, group.indices, plane_index, plane, how,
                                          features, max_move_mm)
                point = marker_point({**circle, **fields})
            else:
                fields = {"dot": measure_marker_point(circle, group_points)}
                point = marker_point(fields)
                fields["rim_check"] = rim_check(circle, group_points, group.indices, features=features)
                fields["feature_quality"] = with_rim_quality(circle.get("feature_quality"), fields["rim_check"])
            if point is None:
                unmeasurable.append(f"{group.name}/{circle.get('name', index)}")
            changes = {key: value for key, value in fields.items() if not _same(value, circle.get(key))}
            if changes:
                edits.append((group.id, int(circle.get("circle_index", index)), changes))
    return edits, unmeasurable


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.array_equal(a, b)
    return a == b


def rim_check_warnings(c: Mapping, *, centre_warning_mm: float = DETECT_DISAGREE_MM) -> list[str]:
    """Warnings from a rim fit's :func:`rim_check` record (none without one)."""
    chk = c.get("rim_check")
    if not chk:
        return []
    out = []
    if chk.get("detect") is None:
        out.append(NO_DETECT_WARNING)
    elif chk["detect_offset_mm"] >= centre_warning_mm:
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


RIM_FIT_REASONS = frozenset({"uv_selection", "rim_click", "rim_detect"})
