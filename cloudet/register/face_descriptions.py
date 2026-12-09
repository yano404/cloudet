"""Face descriptions."""

from __future__ import annotations

import numpy as np


def words(d_um: float | None, surface: str = "plane") -> str:
    """A gap's sign in words: behind (farther from you) or in front (nearer); on a cylinder: inside or outside."""
    if d_um is None or not np.isfinite(d_um):
        return ""
    if surface == "cylinder":
        return "inside (nearer the axis)" if d_um < 0 else "outside (farther from the axis)"
    return "behind (farther)" if d_um < 0 else "in front (nearer)"


def height_words(face) -> str:
    """What a face's heights are, in words: from its plane, or radial from its cylinder."""
    if getattr(face, "surface", "plane") == "cylinder":
        return "their radial differences from the cylinder (+ outside)"
    return "their heights from the face's plane"
