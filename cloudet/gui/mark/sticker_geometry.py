"""Build the displayed ring of a fitted sticker."""

import numpy as np

from cloudet.core.circle_refinement import Circle
from cloudet.core.plane_geometry import plane_axes_from_reference
from cloudet.data.schema import circle_from_json


def sticker_ring(entry, samples):
    """Return the circle and sampled ring in scan coordinates."""
    try:
        circle = circle_from_json(entry)
    except (KeyError, TypeError, ValueError):
        return None
    normal = np.asarray(circle.normal)
    norm = np.linalg.norm(normal)
    if not norm:
        return None
    normal = normal / norm
    seed = np.eye(3)[np.argmin(np.abs(normal))]
    u, v = plane_axes_from_reference(normal, seed)
    return circle, circle_rim_points(circle, samples, u, v)


def circle_rim_points(circle: Circle, samples: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Sample one turn of the rim in the specified in-plane directions."""
    phase = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    return circle.center + circle.radius_mm * (np.cos(phase)[:, None] * u + np.sin(phase)[:, None] * v)
