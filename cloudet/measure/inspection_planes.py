"""Compare the fitted surfaces on the two sides of a residual patch."""

from collections import defaultdict

import numpy as np

from cloudet.core.block_plane_fit import MIN_SURFACE_POINTS
from cloudet.core.plane_opening import plane_opening


def split_opening(patch, samples, frame, *, compute_backend="auto"):
    """Compare a patch and its surroundings using adequate support from each scan."""
    by_scan = defaultdict(list)
    for index, points in samples.scans.items():
        by_scan[samples.source_keys[index][0].scan].append(points)
    in_patch, outside = [], []
    for sources in by_scan.values():
        points = np.unique(np.concatenate(sources), axis=0) if len(sources) > 1 else sources[0]
        inside = patch.contains(frame.project(points))
        if np.count_nonzero(inside) >= MIN_SURFACE_POINTS:
            in_patch.append(points[inside])
        if np.count_nonzero(~inside) >= MIN_SURFACE_POINTS:
            outside.append(points[~inside])
    if not in_patch or not outside:
        return None
    return plane_opening(np.concatenate(in_patch), np.concatenate(outside), compute_backend=compute_backend)
