"""Size the search for points on a cylinder seeded by three picks."""

import numpy as np

from cloudet.core.picking import resolve_cylinder_shell_mm


AXIAL_SEARCH_MARGIN_MM = 5.0  # Extra radius around the shell's far axial end.
MIN_LOCAL_RADIUS_FACTOR = 8.0  # Keep a search large enough relative to the local fit.
MIN_SEARCH_RADIUS_MM = 40.0  # Minimum search radius for a small cylinder.


def cylinder_seed_search(cylinder, seeds, detection) -> tuple[float, float, float, np.ndarray]:
    """Return shell half-width, axial half-length, search radius and seed centre."""
    half_width, half_length = resolve_cylinder_shell_mm(
        float(cylinder.radius_mm),
        shell_half_width_mm=float(detection.cylinder_shell_half_width_mm) or None,
        axial_half_length_mm=float(detection.cylinder_axial_half_length_mm) or None,
    )
    shell_radius = float(np.hypot(float(cylinder.radius_mm) + half_width, half_length) + AXIAL_SEARCH_MARGIN_MM)
    span = max(float(np.linalg.norm(seeds[i] - seeds[j])) for i, j in ((0, 1), (0, 2), (1, 2)))
    radius = max(shell_radius, MIN_LOCAL_RADIUS_FACTOR * float(detection.local_radius_mm),
                 MIN_SEARCH_RADIUS_MM, 0.5 * span + half_width)
    centre = (seeds[0] + seeds[1] + seeds[2]) / 3.0
    return half_width, half_length, radius, centre
