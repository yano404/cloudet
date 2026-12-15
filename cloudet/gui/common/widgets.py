"""Shared Qt widgets and styling for cloudet."""

from __future__ import annotations

import numpy as np

from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QLabel


from cloudet.gui.common.appearance import muted_text


def muted_label(text):
    """Create a secondary label using the current platform palette."""
    label = QLabel(text)
    palette = label.palette()
    palette.setColor(QPalette.WindowText, muted_text(palette))
    label.setPalette(palette)
    label.setForegroundRole(QPalette.WindowText)
    label.setWordWrap(True)
    return label

GROUP_COLORS = [
    (0.90, 0.25, 0.25), (0.25, 0.55, 0.95), (0.20, 0.75, 0.35),
    (0.95, 0.75, 0.20), (0.75, 0.35, 0.85), (0.20, 0.80, 0.80),
    (0.95, 0.45, 0.15), (0.60, 0.60, 0.60),
]

def plane_color(gid: int) -> np.ndarray:
    """Choose a repeatable display colour from the plane's ID."""
    return np.asarray(GROUP_COLORS[gid % len(GROUP_COLORS)], dtype=np.float64)
