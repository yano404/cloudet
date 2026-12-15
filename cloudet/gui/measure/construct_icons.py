"""Draw each construction's selected geometry and resulting geometry."""

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPen, QPixmap, QPolygonF


ICON_SIZE = QSize(25, 18)


@dataclass(frozen=True)
class _Diagram:
    selected: tuple = ()
    result: tuple = ()
    selected_points: tuple = ()
    result_points: tuple = ()


def _plane(height):
    return ((2, height), (10, height - 4), (23, height - 4), (15, height), (2, height))


_LOWER_PLANE = _plane(15)
_UPPER_PLANE = _plane(8)
_LINE = ((4, 14), (21, 4))
_LINE_TOP = ((3, 5), (22, 5))
_LINE_BOTTOM = ((3, 14), (22, 14))
_AXIS = ((12.5, 2), (12.5, 16))
_TURN = ((4, 8), (7, 5), (12, 4), (17, 5), (21, 8))
_CORNER = ((4, 14), (12.5, 9), (21, 14))
_DISTANCE = ((4, 9), (21, 9))
_EYE_OUTLINE = ((2, 9), (7, 5), (12.5, 4), (18, 5), (23, 9), (18, 13), (12.5, 14), (7, 13), (2, 9))
_PUPIL = ((12.5, 6), (15, 7), (16, 9), (15, 11), (12.5, 12), (10, 11), (9, 9), (10, 7), (12.5, 6))

_DIAGRAMS = {
    "offset": _Diagram((_LOWER_PLANE,), (_UPPER_PLANE,)),
    "plane_from_plane_point": _Diagram((_LOWER_PLANE,), (_UPPER_PLANE,), ((14, 5),)),
    "plane_from_line_point": _Diagram((_LINE,), (_plane(12),), ((20, 14),)),
    "plane_from_two_lines": _Diagram((_LINE_TOP, _LINE_BOTTOM), (_plane(11),)),
    "rotate_plane_about_line": _Diagram((_LOWER_PLANE, _AXIS), (_TURN,)),
    "intersect_planes": _Diagram((_LOWER_PLANE, _LINE), (_LINE_TOP,)),
    "line_from_point_normal": _Diagram((_LOWER_PLANE,), (_AXIS,), ((12.5, 6),)),
    "line_from_two_points": _Diagram(result=(_LINE,), selected_points=((4, 14), (21, 4))),
    "rotate_line_about_line": _Diagram((_AXIS, _LINE_BOTTOM), (_TURN, _LINE)),
    "intersect_line_plane": _Diagram((_LOWER_PLANE, _AXIS), result_points=((12.5, 12),)),
    "intersect_three_planes": _Diagram((_CORNER, ((12.5, 2), (12.5, 9))), result_points=((12.5, 9),)),
    "midpoint_line_planes": _Diagram((_UPPER_PLANE, _LOWER_PLANE, _AXIS), result_points=((12.5, 9),)),
    "rotate_point_about_line": _Diagram((_AXIS,), (_TURN,), ((4, 8),), ((21, 8),)),
    "intersect_normal_plane": _Diagram((_UPPER_PLANE, _LOWER_PLANE, _AXIS), result_points=((12.5, 13),)),
    "distance": _Diagram((((4, 5), (4, 13)), ((21, 5), (21, 13))), (_DISTANCE,)),
    "angle": _Diagram((((21, 14), (4, 14), (17, 4)),), (((10, 14), (10, 12), (9, 10)),)),
    "centre": _Diagram((((4, 4), (21, 4), (21, 14), (4, 14), (4, 4)),), result_points=((12.5, 9),)),
    "align": _Diagram((_PUPIL,), (_EYE_OUTLINE,)),
    "survey": _Diagram((_DISTANCE,), (_AXIS, _LINE)),
}


def _draw_geometry(painter, strokes, points, colour):
    pen = QPen(colour, 1.4)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    painter.setPen(pen)
    for stroke in strokes:
        painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in stroke]))
    painter.setPen(Qt.NoPen)
    painter.setBrush(colour)
    for x, y in points:
        painter.drawEllipse(QPointF(x, y), 2, 2)


def construct_icon(command, palette, ratio):
    """Create a palette-aware diagram for a recipe operation or Measure action."""
    diagram = _DIAGRAMS[command]
    dark = palette.color(QPalette.Base).lightness() < 128
    background = QPixmap(round(ICON_SIZE.width() * ratio), round(ICON_SIZE.height() * ratio))
    background.setDevicePixelRatio(ratio)
    background.fill(Qt.transparent)
    painter = QPainter(background)
    painter.setRenderHint(QPainter.Antialiasing)
    _draw_geometry(painter, diagram.selected, diagram.selected_points, QColor("#b5bac2" if dark else "#747980"))
    _draw_geometry(painter, diagram.result, diagram.result_points, QColor("#85b5ff" if dark else "#256ad9"))
    painter.end()
    return QIcon(background)
