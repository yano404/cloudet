"""Estimate the displayed outline of a plane from its points."""

import numpy as np
from scipy.spatial import ConvexHull


def outline(points):
    """Project points in their fitted plane and return the ordered extent."""
    if len(points) < 3:
        return points
    centre = points.mean(axis=0)
    _, singular, vectors = np.linalg.svd(points - centre, full_matrices=False)
    axes = vectors[:2]
    if singular[0] == 0:
        return points[:1]
    local = (points - centre) @ axes.T
    if singular[1] <= np.finfo(float).eps * singular[0] * len(points):
        return points[[int(np.argmin(local[:, 0])), int(np.argmax(local[:, 0]))]]
    return centre + local[ConvexHull(local).vertices] @ axes


