"""Refit a merged Mark plane and identify the stickers that carry over."""

from dataclasses import dataclass, replace

import numpy as np

from cloudet.data.marker_types import circle_key, marker_point
from cloudet.data.sticker_correspondence import StickerPoint, correspond_stickers
from cloudet.mark.plane_fitting import fit_plane
from cloudet.mark.plane_state import PlaneRegion, thaw
from cloudet.mark.sticker_measurements import measure_scan_markers


MERGE_MARKER_WORKERS = 2  # Bound concurrent neighbourhoods while fitting merged faces.


@dataclass(frozen=True)
class MergeFit:
    """The prepared geometry and the outcome of sticker correspondence."""

    plane: PlaneRegion
    carried: tuple[str, ...]
    refused: tuple[str, ...]


def merged_region(planes) -> PlaneRegion:
    """Combine the selected points and express each sticker's inliers in that region."""
    target, *others = planes
    indices = np.unique(np.concatenate([plane.indices for plane in planes]))
    target_ids = [int(circle.get("circle_index", index)) for index, circle in enumerate(target.entities("circle"))]
    next_index = max(target_ids, default=-1) + 1
    circles = [_reindexed_circle(circle, identity, target.indices, indices)
               for identity, circle in zip(target_ids, target.entities("circle"))]
    for plane in others:
        for circle in plane.entities("circle"):
            circles.append(_reindexed_circle(circle, next_index, plane.indices, indices))
            next_index += 1
    return replace(target, indices=indices, fit={"plane": None, "circles": circles})


def _reindexed_circle(circle, identity, previous_rows, merged_rows):
    result = {**thaw(circle), "circle_index": identity}
    if (rows := result.get("inlier_local")) is not None:
        result["inlier_local"] = np.searchsorted(merged_rows, previous_rows[np.asarray(rows, dtype=int)])
    result.pop("inlier_indices_file", None)
    return result


def fit_merged_plane(scan, cloud, region, previous, detection, features, max_move_mm) -> MergeFit:
    """Fit with the usual plane fitter, then remeasure the stickers on its points."""
    fit = fit_plane(cloud, region, ransac_backend=detection.ransac_backend, compute_backend=detection.compute_backend)
    fitted = replace(region, fit=fit)
    changes, unmeasurable = measure_scan_markers((fitted,), cloud, features, max_move_mm, workers=MERGE_MARKER_WORKERS)
    changed = {identity: fields for _, identity, fields in changes}
    circles = [{**circle, **changed.get(circle["circle_index"], {})} for circle in fit["circles"]]
    carried, refused = _carry_stickers(scan, region.id, previous, circles)
    refused += tuple(f"{name}: marker point could not be remeasured" for name in unmeasurable)
    return MergeFit(replace(region, fit={**fit, "circles": circles}), carried, refused)


def _sticker_point(scan, plane, index, circle):
    xyz = marker_point(circle)
    if xyz is None and circle.get("center") is not None:
        xyz = tuple(circle["center"])
    return StickerPoint(scan, xyz, circle_key(scan, plane, int(circle.get("circle_index", index))))


def _carry_stickers(scan, target, planes, circles):
    earlier = [(plane, index, circle) for plane in planes for index, circle in enumerate(plane.entities("circle"))]
    matched = correspond_stickers(
        [_sticker_point(scan, plane.id, index, circle) for plane, index, circle in earlier],
        [_sticker_point(scan, target, index, circle) for index, circle in enumerate(circles)],
    )
    pairs = matched.previous_measurement_rows
    carried, refused = [], []
    for index, circle in enumerate(circles):
        for field in ("name", "name_auto", "merge_source"):
            circle.pop(field, None)
        circle["merge_source"] = None
        if index in pairs:
            plane, old_index, old = earlier[pairs[index]]
            circle.update({key: old[key] for key in ("name", "name_auto") if key in old})
            source = _source_name(plane, old_index, old)
            circle["merge_source"] = source
            carried.append(source)
    kept = set(pairs.values())
    for index, (plane, old_index, circle) in enumerate(earlier):
        if index not in kept:
            why = "several stickers share the same point" if index in matched.ambiguous_previous else "the point changed"
            refused.append(f"{_source_name(plane, old_index, circle)}: {why}; previous sticker details were not carried")
    return tuple(carried), tuple(refused)


def _source_name(plane, index, circle):
    return f"{plane.name}/{circle.get('name') or 'cir' + str(circle.get('circle_index', index))}"
