"""Find and rank circular markers from both sides of a supporting plane."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cloudet.core.circle_detection import near_registered_circle
from cloudet.core.circle_feature import CircleFeatureFit, FaceCloud, FeatureFrame, detect_circle_features
from cloudet.mark.stickers import rim_fit_from_detect


@dataclass(frozen=True)
class MarkerDetection:
    """New candidates and the number of registered circles found when there are none."""

    candidates: tuple[CircleFeatureFit, ...] = ()
    side: int = 1
    already_registered: int = 0


def detect_markers(points, plane, basis, existing_centers, diameter_mm, params):
    """Return detections from the face side with the strongest candidates."""
    center = np.asarray(basis["center"], dtype=np.float64)
    origin = center - plane.signed_distances(center[None, :])[0] * plane.normal
    offsets = np.asarray(existing_centers, dtype=np.float64).reshape(-1, 3) - origin
    faces = {}
    ranked = []
    for side in (1, -1):
        frame = FeatureFrame.from_axes(origin, basis["u"], basis["v"], side * plane.normal)
        cloud = FaceCloud(points, frame, float(params.slab_mm))
        exclude = np.array([(offset @ frame.u, offset @ frame.v) for offset in offsets]).reshape(-1, 2)
        faces[side] = cloud, exclude
        candidates = detect_circle_features(cloud, None, diameter_mm, params, exclude_uv=exclude)
        if candidates:
            ranked.append((side, candidates))
    if ranked:
        side, candidates = min(ranked, key=lambda result: _rank(result[1]))
        return MarkerDetection(tuple(candidates), side)
    if not len(offsets):
        return MarkerDetection()
    registered = []
    for cloud, exclude in faces.values():
        all_circles = detect_circle_features(cloud, None, diameter_mm, params)
        matches = [fit for fit in all_circles if near_registered_circle(fit.center_uv, exclude, diameter_mm / 2)]
        if matches:
            registered.append(matches)
    return MarkerDetection(already_registered=len(min(registered, key=_rank, default=())))


def _rank(candidates):
    return (-sum(fit.ok for fit in candidates), -len(candidates),
            float(np.mean([fit.mismatch for fit in candidates])))


def refit_marker_candidates(points, indices, plane, candidates, features, max_move_mm):
    """Refine reviewed detections with the same rim fit used for manual markers."""
    entries, missed = [], []
    for number, candidate in enumerate(candidates, start=1):
        refit = rim_fit_from_detect(
            points, plane, candidate.circle.center, float(candidate.circle.diameter_mm),
            plane_indices=indices, features=features,
            max_move_mm=max_move_mm, up_normal=candidate.up_normal,
        )
        if refit.entry is None:
            u, v = candidate.center_uv
            missed.append(f"candidate {number} at u={u:.1f} v={v:.1f}: {refit.failed}")
        else:
            entries.append(refit.entry)
    return entries, missed
