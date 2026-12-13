"""Shared Qt widgets and styling for cloudet."""

from __future__ import annotations

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QLabel


def muted_text(palette):
    """Blend the text and background roles for readable secondary text."""
    foreground, background = palette.color(QPalette.Text), palette.color(QPalette.Base)
    text_weight = 0.64  # Keep captions softer than headings while retaining contrast.
    return QColor.fromRgbF(*(text_weight * text + (1 - text_weight) * base
                             for text, base in zip(foreground.getRgbF(), background.getRgbF())))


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
    return np.asarray(GROUP_COLORS[gid % len(GROUP_COLORS)], dtype=np.float64)


def set_visibility_checkbox(item, column, visible):
    """Use the native Browser checkbox to indicate whether geometry is visible."""
    item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
    item.setCheckState(column, Qt.Checked if visible else Qt.Unchecked)
