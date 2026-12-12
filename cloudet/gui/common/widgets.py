"""Shared Qt widgets and styling for cloudet."""

from __future__ import annotations

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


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

# The window's dock separators: a wider grab (the line between the docks stays thin: transparent until hovered)
SEPARATOR_PX = 7
SEPARATOR_STYLE = f"""
QMainWindow::separator {{ width: {SEPARATOR_PX}px; height: {SEPARATOR_PX}px; background: transparent; }}
QMainWindow::separator:hover {{ background: rgba(0, 0, 0, 38); }}
"""
# A splitter's handle: the same grab, as thin to the eye
SPLITTER_STYLE = """
QSplitter::handle { background: transparent; }
QSplitter::handle:hover { background: rgba(0, 0, 0, 38); }
"""

UI_STYLE = """
QFrame#card {
    background: palette(base);
    border: 1px solid palette(mid);
    border-radius: 8px;
}
QLabel#sectionTitle,
QToolButton#sectionTitle {
    color: palette(mid);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}
QToolButton#sectionTitle {
    border: none;
    background: transparent;
    padding: 0px;
}
QToolButton#sectionTitle:hover {
    color: palette(text);
}
QLabel#muted {
    color: palette(mid);
    font-size: 11px;
}
/* A stylesheet on a QPushButton drops the native macOS look entirely, so
   every role has to draw its own background, border and states — without
   them a button reads as disabled. */
QPushButton#primaryBtn {
    font-weight: 700;
    border-radius: 6px;
    padding: 5px 10px;
    border: 1px solid palette(highlight);
    background: palette(highlight);
    color: palette(highlighted-text);
}
QPushButton#primaryBtn:hover:!disabled {
    background: palette(highlight);
    border-color: palette(text);
}
QPushButton#primaryBtn:pressed {
    background: palette(dark);
    border-color: palette(dark);
}
QPushButton#secondaryBtn {
    border-radius: 6px;
    padding: 5px 10px;
    border: 1px solid palette(mid);
    background: palette(button);
    color: palette(button-text);
}
QPushButton#secondaryBtn:hover:!disabled {
    border-color: palette(highlight);
}
QPushButton#secondaryBtn:pressed {
    background: palette(midlight);
}
QPushButton#dangerBtn {
    border-radius: 6px;
    padding: 5px 10px;
    border: 1px solid #a44;
    background: palette(button);
    color: #a44;
}
QPushButton#dangerBtn:hover:!disabled {
    background: #a44;
    color: palette(highlighted-text);
}
QPushButton#dangerBtn:pressed {
    background: #833;
    border-color: #833;
    color: palette(highlighted-text);
}
QPushButton#primaryBtn:disabled,
QPushButton#secondaryBtn:disabled,
QPushButton#dangerBtn:disabled,
QPushButton#phaseRegister:disabled,
QPushButton#phaseMeasure:disabled {
    background: palette(window);
    border-color: palette(midlight);
    color: palette(mid);
}
/* Phase toggle: inactive looks like secondary; active uses a fixed hue so
   Register (blue) and Measure (teal) stay distinct regardless of theme. */
QPushButton#phaseRegister,
QPushButton#phaseMeasure {
    border-radius: 6px;
    padding: 5px 10px;
    border: 1px solid palette(mid);
    background: palette(button);
    color: palette(button-text);
    font-weight: 600;
}
QPushButton#phaseRegister:hover:!disabled,
QPushButton#phaseMeasure:hover:!disabled {
    border-color: palette(highlight);
}
QPushButton#phaseRegister:checked {
    background: #2c5aa0;
    border-color: #2c5aa0;
    color: #ffffff;
    font-weight: 700;
}
QPushButton#phaseMeasure:checked {
    background: #0d7a6f;
    border-color: #0d7a6f;
    color: #ffffff;
    font-weight: 700;
}
QLabel#phaseBannerRegister,
QLabel#phaseBannerMeasure {
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 11px;
    font-weight: 700;
    background: palette(midlight);
    color: palette(text);
}
QLabel#phaseBannerRegister {
    border: 1px solid #2c5aa0;
    border-left: 6px solid #2c5aa0;
}
QLabel#phaseBannerMeasure {
    border: 1px solid #0d7a6f;
    border-left: 6px solid #0d7a6f;
}
QLabel#badgeOk {
    color: #1f7a1f;
    font-weight: 700;
}
QLabel#badgeWarn {
    color: #a05a00;
    font-weight: 700;
}
QTreeWidget {
    border: 1px solid palette(mid);
    border-radius: 6px;
    alternate-background-color: palette(alternate-base);
}
QTreeWidget::item:selected {
    background: palette(highlight);
    color: palette(highlighted-text);
}
QToolTip {
    padding: 8px;
    border: 1px solid palette(mid);
    border-radius: 5px;
    background: palette(base);
    color: palette(text);
}
"""


class SectionCard(QFrame):
    """A titled card whose contents may be folded by its heading."""

    def __init__(self, heading: str, *, expanded: bool = True, header_extra: QWidget | None = None):
        super().__init__()
        self.setObjectName("card")
        card_layout = QVBoxLayout(self)
        card_layout.setContentsMargins(10, 8, 10, 8)
        card_layout.setSpacing(6)

        self._heading = QToolButton(self)
        self._heading.setObjectName("sectionTitle")
        self._heading.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._heading.setText(heading)
        self._heading.setCheckable(True)
        self._heading.setChecked(expanded)
        self._heading.setAutoRaise(True)
        self._heading.setCursor(Qt.PointingHandCursor)
        self._heading.setToolTip("Click to expand or collapse this section.")

        self._body = QWidget(self)
        self.body_layout = QVBoxLayout(self._body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(6)
        self._heading.toggled.connect(self._show_body)
        self._show_body(expanded)

        if header_extra is None:
            card_layout.addWidget(self._heading)
        else:
            header = QHBoxLayout()
            header.setContentsMargins(0, 0, 0, 0)
            header.setSpacing(6)
            header.addWidget(self._heading, stretch=1)
            header.addWidget(header_extra)
            card_layout.addLayout(header)
        card_layout.addWidget(self._body)

    def set_title(self, heading: str) -> None:
        """Change the title without affecting the open or closed state."""
        self._heading.setText(heading)

    def _show_body(self, expanded: bool) -> None:
        self._body.setVisible(expanded)
        self._heading.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.setMaximumHeight(16777215 if expanded else self._heading.sizeHint().height() + 20)


def make_collapsible_card(
    heading: str,
    *,
    expanded: bool = True,
    header_extra: QWidget | None = None,
) -> tuple[SectionCard, QVBoxLayout]:
    """Create a titled card and return its layout for content."""
    card = SectionCard(heading, expanded=expanded, header_extra=header_extra)
    return card, card.body_layout


def plane_color(gid: int) -> np.ndarray:
    return np.asarray(GROUP_COLORS[gid % len(GROUP_COLORS)], dtype=np.float64)


def set_visibility_checkbox(item, column, visible):
    """Use the native Browser checkbox to indicate whether geometry is visible."""
    item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
    item.setCheckState(column, Qt.Checked if visible else Qt.Unchecked)
