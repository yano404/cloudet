"""Refit a merged Mark plane and identify the stickers that carry over."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from cloudet.data.marker_types import circle_key, marker_point
from cloudet.data.markers import STICKER_CLASS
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


@dataclass(frozen=True)
class _CircleOrigin:
    plane: PlaneRegion
    index: int
    circle: Mapping

    def origin_circle_key(self, scan):
        """Keep the source circle's identity when it receives a merged index."""
        return circle_key(scan, self.plane.id, self.index)

    def origin_circle_label(self):
        """Name the source in the merge outcome."""
        return f"{self.plane.name}/{self.circle.get('name') or f'cir{self.index}'}"


@dataclass(frozen=True)
class MergedRegion:
    """The union of the picked points and the origin of each reindexed circle."""

    scan: str
    plane: PlaneRegion
    origins: dict[int, _CircleOrigin]


def merged_region(scan, planes) -> MergedRegion:
    """Combine the selected points and express each sticker's inliers in that region."""
    target, *others = planes
    indices = np.unique(np.concatenate([plane.indices for plane in planes]))
    origins = {}
    for index, circle in enumerate(target.entities("circle")):
        identity = int(circle.get("circle_index", index))
        if identity in origins:
            raise ValueError(f"Plane {target.name} has more than one circle numbered {identity}.")
        origins[identity] = _CircleOrigin(target, identity, circle)
    next_index = max(origins, default=-1) + 1
    for plane in others:
        for index, circle in enumerate(plane.entities("circle")):
            origins[next_index] = _CircleOrigin(plane, int(circle.get("circle_index", index)), circle)
            next_index += 1
    circles = [_reindexed_circle(origin.circle, identity, origin.plane.indices, indices)
               for identity, origin in origins.items()]
    return MergedRegion(scan, replace(target, indices=indices, fit={"plane": None, "circles": circles}), origins)


def _reindexed_circle(circle, identity, previous_rows, merged_rows):
    result = {**thaw(circle), "circle_index": identity}
    if (rows := result.get("inlier_local")) is not None:
        result["inlier_local"] = np.searchsorted(merged_rows, previous_rows[np.asarray(rows, dtype=int)])
    result.pop("inlier_indices_file", None)
    return result


def fit_merged_plane(merge, cloud, detection, features, max_move_mm, *, saved_observations=()) -> MergeFit:
    """Fit with the usual plane fitter, then remeasure the stickers on its points."""
    fit = fit_plane(cloud, merge.plane, ransac_backend=detection.ransac_backend, compute_backend=detection.compute_backend)
    fitted = replace(merge.plane, fit=fit)
    changes, unmeasurable = measure_scan_markers((fitted,), cloud, features, max_move_mm, workers=MERGE_MARKER_WORKERS)
    changed = {identity: fields for _, identity, fields in changes}
    circles = [{**circle, **changed.get(circle["circle_index"], {})} for circle in fit["circles"]]
    carried, refused = _carry_stickers(merge, circles, saved_observations)
    refused += tuple(f"{name}: marker point could not be remeasured" for name in unmeasurable)
    return MergeFit(replace(fitted, fit={**fit, "circles": circles}), carried, refused)


def _sticker_point(scan, key, circle):
    xyz = marker_point(circle)
    if xyz is None and circle.get("center") is not None:
        xyz = tuple(circle["center"])
    diameter = circle.get("diameter_mm")
    radius = None if diameter is None else float(diameter) / 2
    return StickerPoint(scan, xyz, key, radius)


def _carry_stickers(merge, circles, saved_observations):
    earlier = tuple(merge.origins.values())
    prior_names = defaultdict(list)
    for observation in saved_observations:
        if observation.kind == STICKER_CLASS and observation.scan == merge.scan:
            prior_names[observation.circle_key].append(observation.marker)
    matched = correspond_stickers(
        [_sticker_point(merge.scan, origin.origin_circle_key(merge.scan), origin.circle) for origin in earlier],
        [_sticker_point(merge.scan, merge.origins[circle["circle_index"]].origin_circle_key(merge.scan), circle) for circle in circles],
    )
    pairs = matched.previous_name_rows
    carried, refused = [], []
    for index, circle in enumerate(circles):
        for field in ("name", "name_auto", "merge_source"):
            circle.pop(field, None)
        circle["merge_source"] = None
        if index in pairs:
            origin = earlier[pairs[index]]
            circle.update({key: origin.circle[key] for key in ("name", "name_auto") if key in origin.circle})
            previous = prior_names[origin.origin_circle_key(merge.scan)]
            if not circle.get("name") and len(previous) == 1:
                circle.update(name=previous[0], name_auto=True)
            source = origin.origin_circle_label()
            circle["merge_source"] = source
            carried.append(source)
    kept = set(pairs.values())
    for index, origin in enumerate(earlier):
        if index not in kept:
            why = ("several stickers share the same point" if index in matched.ambiguous_previous
                   else "the remeasured point did not match")
            refused.append(f"{origin.origin_circle_label()}: {why}; the previous sticker name was not carried")
    return tuple(carried), tuple(refused)
