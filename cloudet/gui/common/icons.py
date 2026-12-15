"""Application icons shipped with the UI package.

Uses the mark-only asset (no wordmark text). Wordmark lives under ``docs/assets/``
for README / documentation branding.
"""

from __future__ import annotations

from functools import partial
from importlib import resources

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF


_ICON_GRID = 24  # Logical size of the path coordinate system.
_ICON_DPR = 2  # Keep small outline icons sharp on Retina displays.
_DIAGRAM_STROKE = 1.4  # Line width in logical pixels for small geometry diagrams.
_DIAGRAM_POINT_RADIUS = 2  # Point radius in the same coordinate system.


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


def cube_icon(colour) -> QIcon:
    """Draw the cube used for display settings."""
    paths = (
        ((12, 2), (21, 7), (21, 17), (12, 22), (3, 17), (3, 7), (12, 2)),
        ((3, 7), (12, 12), (21, 7)),
        ((12, 12), (12, 22)),
    )
    return _outline_icon(paths, colour)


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


def _outline_icon(paths, colour) -> QIcon:
    return _paint_icon(QSize(_ICON_GRID, _ICON_GRID), _ICON_DPR,
                       partial(_draw_outline, paths=paths, colour=colour))


def _draw_outline(painter, *, paths, colour):
    painter.setPen(QPen(colour, 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    for first, *points in paths:
        path = QPainterPath()
        path.moveTo(*first)
        for point in points:
            path.lineTo(*point)
        painter.drawPath(path)


def geometry_icon(size, ratio, layers, *, grid) -> QIcon:
    """Fit the diagram's grid into the icon, scaling its strokes and points together."""
    return _paint_icon(size, ratio, partial(_draw_geometry, size=size, grid=grid, layers=layers))


def _draw_geometry(painter, *, size, grid, layers):
    scale = min(size.width() / grid.width(), size.height() / grid.height())
    painter.translate((size.width() - scale * grid.width()) / 2, (size.height() - scale * grid.height()) / 2)
    painter.scale(scale, scale)
    for strokes, points, colour in layers:
        painter.setPen(QPen(colour, _DIAGRAM_STROKE, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for stroke in strokes:
            painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in stroke]))
        painter.setPen(Qt.NoPen)
        painter.setBrush(colour)
        for x, y in points:
            painter.drawEllipse(QPointF(x, y), _DIAGRAM_POINT_RADIUS, _DIAGRAM_POINT_RADIUS)


def _paint_icon(size, ratio, draw):
    pixmap = QPixmap(round(size.width() * ratio), round(size.height() * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    draw(painter)
    painter.end()
    return QIcon(pixmap)
