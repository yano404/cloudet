"""Find and rank circular markers from both sides of a supporting plane."""

from __future__ import annotations

import numpy as np

from cloudet.core.circular_feature import FaceCloud, FeatureFrame, detect_circular_features
from cloudet.mark.stickers import rim_fit_from_detect


def detect_markers(points, plane, basis, existing_centers, diameter_mm, params):
    """Return candidates from the face side that has the strongest detection."""
    center = np.asarray(basis["center"], dtype=np.float64)
    origin = center - plane.signed_distances(center[None, :])[0] * plane.normal
    offsets = np.asarray(existing_centers, dtype=np.float64).reshape(-1, 3) - origin
    ranked = []
    for side in (1, -1):
        frame = FeatureFrame.from_axes(origin, basis["u"], basis["v"], side * plane.normal)
        cloud = FaceCloud(points, frame, float(params.slab_mm))
        exclude = np.array([(offset @ frame.u, offset @ frame.v) for offset in offsets]).reshape(-1, 2)
        candidates = detect_circular_features(cloud, None, diameter_mm, params, exclude_uv=exclude)
        if candidates:
            rank = (-sum(fit.ok for fit in candidates), -len(candidates),
                    float(np.mean([fit.mismatch for fit in candidates])))
            ranked.append((rank, side, candidates))
    if not ranked:
        return None, 1
    _, side, candidates = min(ranked, key=lambda result: result[0])
    return candidates, side


def refit_marker_candidates(points, indices, plane, plane_index, candidates, features, max_move_mm):
    """Refine reviewed detections with the same rim fit used for manual markers."""
    entries, missed = [], []
    for number, candidate in enumerate(candidates, start=1):
        refit = rim_fit_from_detect(
            points, plane, candidate.circle.center, float(candidate.circle.diameter_mm),
            plane_index=plane_index, group_indices=indices, features=features,
            max_move_mm=max_move_mm, up_normal=candidate.up_normal,
        )
        if refit.entry is None:
            u, v = candidate.center_uv
            missed.append(f"candidate {number} at u={u:.1f} v={v:.1f}: {refit.failed}")
        else:
            entries.append(refit.entry)
    return entries, missed
