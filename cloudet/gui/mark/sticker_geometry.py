"""Build the displayed ring of a fitted sticker."""

import numpy as np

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
    first = np.cross(normal, seed)
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    phase = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    ring = circle.center + (circle.diameter_mm / 2) * (np.cos(phase)[:, None] * first + np.sin(phase)[:, None] * second)
    return circle, ring
