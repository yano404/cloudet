"""Measure sticker points and record their fit quality."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Mapping
import numpy as np
from cloudet.core.circle_features import MarkerDotOptions, marker_dot, rim_fit_finish, scan_line_coverage
from cloudet.core.circle_refinement import marker_circle_stats
from cloudet.data.marker_types import marker_point
from cloudet.mark.constants import FEW_DOT_POINTS, RIM_MAX_MOVE_MM, SPARSE_LINES_MM
from cloudet.data.constants import STICKER_CENTRE_WARNING_MM as DETECT_DISAGREE_MM
from cloudet.core.circle_feature import CircleFeatureParams, FeatureFrame, fit_circle_feature
from cloudet.core.constants import FIT_MAX_THRESHOLD_MM as RIM_THRESHOLD_MM
from cloudet.core.plane_geometry import plane_uv_basis
from cloudet.data.schema import circle_from_json, circle_to_json, plane_from_json
from cloudet.mark.plane_state import thaw


RIM_FINISH_FAILED_WARNING = "{why} (not exported)"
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


def detect_marker_point(c: Mapping, max_move_mm: float | None = None) -> tuple[float, float, float] | None:
    """The marker point with Detect's centre (:func:`rim_check`'s independent
    centre) instead of the rim fit's: :func:`marker_point` moved in the face
    by the difference of the two centres (the local face and the dot's height
    are the same). None without a marker point, without Detect's centre, or
    when Detect's centre is more than ``max_move_mm`` (default
    :data:`RIM_MAX_MOVE_MM`, the rim fit's own limit) from the rim fit's in
    the face: then it is another edge's, not this sticker's."""
    point_on_dot = marker_point(c)
    detected_center = (c.get("rim_check") or {}).get("detect_center")
    if point_on_dot is None or detected_center is None:
        return None
    face_normal = np.asarray(c["dot"]["normal"], dtype=np.float64)
    center_difference = np.asarray(detected_center, dtype=np.float64) - np.asarray(c["center"], dtype=np.float64)
    inplane_shift = center_difference - (center_difference @ face_normal) * face_normal
    if float(np.linalg.norm(inplane_shift)) > (RIM_MAX_MOVE_MM if max_move_mm is None else float(max_move_mm)):
        return None
    point = np.asarray(point_on_dot) + inplane_shift
    return (float(point[0]), float(point[1]), float(point[2]))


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


def rim_check(c: Mapping, plane_points: np.ndarray, group_order: np.ndarray, features=None) -> dict:
    """Quality of a rim fit beyond its own residuals, from its plane's points.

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
    quality = scan_line_coverage(plane_points, group_order, circle)
    options = features or CircleFeatureParams()
    u, v = plane_uv_basis(circle.normal)
    best = None
    for side in (1.0, -1.0):
        frame = FeatureFrame.from_axes(circle.center, u, side * v, side * circle.normal)
        fit = fit_circle_feature(plane_points, frame, (0.0, 0.0), circle.diameter_mm, options, from_click=False)
        if fit is not None and (best is None or len(fit.warnings) < len(best.warnings)):
            best = fit
    quality["detect"] = None if best is None else best.metrics()
    quality["detect_offset_mm"] = None
    quality["detect_center"] = None
    if best is not None:
        quality["detect_center"] = [float(x) for x in best.circle.center]
        center_difference = np.asarray(best.circle.center) - circle.center
        inplane_shift = center_difference - (center_difference @ circle.normal) * circle.normal
        quality["detect_offset_mm"] = float(np.linalg.norm(inplane_shift))
    return quality


def with_rim_quality(quality: Mapping | None, chk: Mapping) -> dict:
    """A rim fit's ``feature_quality`` with the independent fit's mismatch and
    coverages (``None`` without one), not placeholders."""
    det = chk.get("detect") or {}
    return {**dict(quality or {}), **{k: det.get(k) for k in ("mismatch", "feature_coverage", "ring_coverage")}}


def rim_circle_entry(cir_res, plane_points: np.ndarray, local, *, how: str,
                     plane_indices, features=None, warnings=(), up_normal=None) -> dict:
    """The record of a rim fit (``how``: one of :data:`RIM_FIT_REASONS`) of a
    circle of a plane: the fit, the black-print height and centre σ, the
    marker point (``dot``) and the rim checks. Fit marker, Detect and Measure
    marker points all store rim fits through this one function (no name: it
    is given when stored). ``up_normal``: the side of the face the sticker is
    on (Detect's), when not the circle's normal side: heights are measured along it."""
    local = np.asarray(local, dtype=np.int64)
    marker = marker_circle_stats(plane_points[local], cir_res.circle, cir_res.inlier_mask, height_points=plane_points)
    height_mm, center_sigma_mm = marker["normal_offset_mm"], marker["center_sigma_mm"]
    flipped = up_normal is not None and float(np.dot(cir_res.circle.normal, up_normal)) < 0
    if flipped and height_mm is not None:
        height_mm = -height_mm  # The sticker is on the other side of the circle's normal.
    entry = {
        **circle_to_json(cir_res.circle),
        "n_points": int(cir_res.n_inliers),
        "status": cir_res.status,
        # circular_feature: Markers export; how: a rim fit
        "reasons": list(cir_res.reasons or []) + ["circular_feature", how],
        "mad_sigma_mm": cir_res.stats_inliers.get("mad_sigma"),
        "threshold_mm": cir_res.threshold,
        "inlier_local": local[np.flatnonzero(cir_res.inlier_mask)].astype(np.int64),
        "n_selected": int(len(local)),
        "center_sigma_mm": center_sigma_mm,
        "normal_offset_mm": height_mm,
        "feature_quality": {"feature_height_mm": height_mm, "center_sigma_mm": center_sigma_mm,
                            "warnings": list(warnings)},
    }
    if up_normal is not None:
        entry["feature_normal"] = [float(x) for x in np.asarray(up_normal) / np.linalg.norm(up_normal)]
    entry["dot"] = measure_marker_point(entry, plane_points)
    quality = rim_check(entry, plane_points, np.asarray(plane_indices), features=features)
    entry["rim_check"] = quality
    entry["feature_quality"] = with_rim_quality(entry["feature_quality"], quality)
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


def rim_fit_from_detect(plane_points: np.ndarray, plane, center, diameter_mm: float, *,
                        plane_indices, features=None, max_move_mm: float = RIM_MAX_MOVE_MM,
                        threshold: float = RIM_THRESHOLD_MM, up_normal=None) -> RimRefit:
    """The rim fit of a sticker Detect found: the finish every rim fit ends
    with (:func:`cloudet.core.circle_features.rim_fit_finish`, a narrow band about the
    radius) started at Detect's centre, which is within ~0.3 mm (no wide
    bands: on a dense flat face they let the circle slide). One that still
    moves more than ``max_move_mm`` in the face has not held to this
    sticker's edge: not used. ``up_normal``: the side of the face Detect
    found the sticker on (its heights are measured along it)."""
    try:
        cir_res, sel, _rounds = rim_fit_finish(plane_points, plane, diameter_mm,
                                               np.asarray(center, dtype=np.float64), threshold=threshold)
    except ValueError as e:
        return RimRefit(None, None, f"no rim fit around Detect's circle ({e})")
    moved = _rim_displacement_mm(cir_res.circle.center, center, plane.normal)
    if moved is None:
        return RimRefit(None, None, NONFINITE_RIM_MOVE)
    if not moved <= max_move_mm:
        return RimRefit(None, moved, f"the rim fit moved {moved:.2f} mm from Detect's centre "
                                     f"(more than {max_move_mm:g} mm: it did not hold to this sticker's edge)")
    entry = rim_circle_entry(cir_res, plane_points, sel, how="rim_detect",
                             plane_indices=plane_indices, features=features, up_normal=up_normal)
    entry["rim_refit"] = {"moved_mm": round(moved, 6)}
    return RimRefit(entry, moved)


def _finish_saved_rim(circle, points, plane_indices, plane, how, features, max_move_mm):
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

    entry = rim_circle_entry(result, points, band, how=how,
                             plane_indices=plane_indices, features=features,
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


def measure_scan_markers(planes, points: np.ndarray, features=None, max_move_mm: float = RIM_MAX_MOVE_MM, *,
                         workers=1) -> tuple[list, list[str]]:
    """Remeasure independent stickers and report their changes in plane order."""
    edits, unmeasurable = [], []
    for region in planes:
        circles = [(index, thaw(circle)) for index, circle in enumerate(region.entities("circle"))
                   if "circular_feature" in (circle.get("reasons") or ())]
        if not circles:
            continue
        points_here = points[region.indices]
        geometry = (region.fit or {}).get("plane")
        plane = None if geometry is None else plane_from_json(geometry)
        measure = partial(_remeasure_circle, region, points_here, plane, features, max_move_mm)
        if workers > 1 and len(circles) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(circles))) as pool:
                measured = list(pool.map(measure, circles))
        else:
            measured = map(measure, circles)
        for change, failure in measured:
            if change is not None:
                edits.append(change)
            if failure is not None:
                unmeasurable.append(failure)
    return edits, unmeasurable


def _remeasure_circle(region, points, plane, features, max_move_mm, target):
    index, circle = target
    source = next((reason for reason in (circle.get("reasons") or ()) if reason in RIM_FIT_REASONS), None)
    if source is not None and plane is not None:
        fields = _finish_saved_rim(circle, points, region.indices, plane, source, features, max_move_mm)
    else:
        fields = {"dot": measure_marker_point(circle, points)}
        fields["rim_check"] = rim_check(circle, points, region.indices, features=features)
        fields["feature_quality"] = with_rim_quality(circle.get("feature_quality"), fields["rim_check"])
    failure = None
    if marker_point({**circle, **fields}) is None:
        failure = f"{region.name}/{circle.get('name', index)}"
    changes = {key: value for key, value in fields.items() if not _same(value, circle.get(key))}
    edit = (region.id, int(circle.get("circle_index", index)), changes) if changes else None
    return edit, failure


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


def measure_marker_point(c: Mapping, plane_points: np.ndarray, *, options: MarkerDotOptions | None = None,
                         **settings) -> dict:
    """The ``dot`` record of a saved circle measured on its plane's points.

    The circle's fit is kept as it is; the local face's normal is turned to
    the side of :func:`height_normal`. Options control sampling around the dot.
    """
    if options is None:
        options = MarkerDotOptions(**settings)
    return marker_dot(plane_points, circle_from_json(dict(c)), up=np.asarray(height_normal(c)), options=options)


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
