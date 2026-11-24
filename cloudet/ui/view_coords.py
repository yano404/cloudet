"""Survey ↔ view coordinates (stateless; the frame is ``win._view_frame``, set by the FRAME card).

The 3D view may show the survey data in an aligned frame (Reduction FRAME →
Align Z). Data stays in survey coordinates; what is drawn, and what a click
on the view gives, goes through these functions. ``frame`` is a
:class:`cloudet.reduction.frame.RigidFrame` or ``None`` (the view shows
survey coordinates).
"""

from __future__ import annotations

import numpy as np

__all__ = ["to_survey_point", "to_view_point", "to_view_points"]


def to_view_points(frame, xyz):
    """Survey points (N, 3) in the view's frame (``xyz`` itself when there is no frame,
    or it is None or empty)."""
    if frame is None or xyz is None:
        return xyz
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.size == 0:
        return arr
    return frame.apply_points(arr)


def to_view_point(frame, xyz) -> np.ndarray:
    """One survey point in the view's frame."""
    p = np.asarray(xyz, dtype=np.float64).reshape(3)
    if frame is None:
        return p
    return frame.apply_points(p)


def to_survey_point(frame, xyz) -> np.ndarray:
    """One point of the view back in survey coordinates."""
    p = np.asarray(xyz, dtype=np.float64).reshape(3)
    if frame is None:
        return p
    return frame.inverse_points(p)
