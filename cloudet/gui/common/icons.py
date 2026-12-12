"""Application icons shipped with the UI package.

Uses the mark-only asset (no wordmark text). Wordmark lives under ``docs/assets/``
for README / documentation branding.
"""

from __future__ import annotations

from importlib import resources

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPainterPath, QPen, QPixmap


_ICON_GRID = 24  # Logical size of the path coordinate system.
_ICON_DPR = 2  # Keep small outline icons sharp on Retina displays.


def app_icon() -> QIcon:
    """Return the cloudet window / Dock icon (mark only; SVG preferred, PNG fallback)."""
    try:
        root = resources.files("cloudet.gui.common.assets")
    except (ModuleNotFoundError, TypeError, AttributeError):
        return QIcon()

    for name in ("cloudet-icon.svg", "cloudet-icon.png"):
        ref = root.joinpath(name)
        try:
            if not ref.is_file():
                continue
        except (OSError, TypeError, AttributeError):
            continue
        try:
            with resources.as_file(ref) as path:
                icon = QIcon(str(path))
        except (FileNotFoundError, OSError, TypeError):
            continue
        if not icon.isNull():
            return icon
    return QIcon()


def cube_icon(colour, *, background=None, size=_ICON_GRID) -> QIcon:
    """Draw the cube used for display settings and the opening panel."""
    paths = (
        ((12, 2), (21, 7), (21, 17), (12, 22), (3, 17), (3, 7), (12, 2)),
        ((3, 7), (12, 12), (21, 7)),
        ((12, 12), (12, 22)),
    )
    return _outline_icon(paths, colour, background=background, size=size)


def chip_icon(colour) -> QIcon:
    """Draw a processor with pins on all sides."""
    body = ((5, 5), (19, 5), (19, 19), (5, 19), (5, 5))
    core = ((9, 9), (15, 9), (15, 15), (9, 15), (9, 9))
    pins = [line for offset in (8, 12, 16)
            for line in (((offset, 2), (offset, 5)), ((offset, 19), (offset, 22)),
                         ((2, offset), (5, offset)), ((19, offset), (22, offset)))]
    return _outline_icon((body, core, *pins), colour)


def project_folder_icon(colour, *, create: bool) -> QIcon:
    """Draw a folder with either a plus mark or its front open."""
    folder = ((3, 19), (3, 5), (10, 5), (12, 8), (20, 8))
    if create:
        paths = (folder + ((20, 12),), ((3, 19), (12, 19)),
                 ((15, 18), (22, 18)), ((18.5, 14.5), (18.5, 21.5)))
    else:
        paths = (folder + ((20, 12),), ((3, 19), (7, 12), (23, 12), (20, 19), (3, 19)))
    return _outline_icon(paths, colour)


def _outline_icon(paths, colour, *, background=None, size=_ICON_GRID) -> QIcon:
    pixmap = QPixmap(size * _ICON_DPR, size * _ICON_DPR)
    pixmap.setDevicePixelRatio(_ICON_DPR)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.scale(size / _ICON_GRID, size / _ICON_GRID)
    if background is not None:
        painter.setPen(Qt.NoPen)
        painter.setBrush(background)
        painter.drawRoundedRect(QRectF(0, 0, _ICON_GRID, _ICON_GRID), 6, 6)
        painter.translate(5, 5)
        painter.scale(0.6, 0.6)
        painter.setBrush(Qt.NoBrush)
    painter.setPen(QPen(colour, 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    for first, *points in paths:
        path = QPainterPath()
        path.moveTo(*first)
        for point in points:
            path.lineTo(*point)
        painter.drawPath(path)
    painter.end()
    return QIcon(pixmap)
