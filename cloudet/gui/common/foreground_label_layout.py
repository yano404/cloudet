"""Keep a world-anchored name clear of nearby screen symbols."""

from PySide6.QtCore import QPointF, QRectF
from vtkmodules.vtkRenderingCore import vtkCoordinate, vtkTextRenderer


def _move_past(interval, occupied, direction):
    start, end = interval if direction > 0 else (-interval[1], -interval[0])
    ranges = occupied if direction > 0 else [(-high, -low) for low, high in occupied]
    distance = 0
    for low, high in sorted(ranges):
        if start + distance < high and end + distance > low:
            distance = high - start
    return direction * distance


def label_position(label, frame, symbols):
    """Find the closest position beside the symbols on either screen axis."""
    left, top, width, height = label.getRect()
    x = max(frame.left(), min(left, frame.right() - width))
    y = max(frame.top(), min(top, frame.bottom() - height))
    label = QRectF(x, y, width, height)
    horizontal = [(mark.left(), mark.right()) for mark in symbols
                  if mark.top() < label.bottom() and mark.bottom() > label.top()]
    vertical = [(mark.top(), mark.bottom()) for mark in symbols
                if mark.left() < label.right() and mark.right() > label.left()]
    offsets = [
        (_move_past((label.left(), label.right()), horizontal, 1), 0),
        (0, _move_past((label.top(), label.bottom()), vertical, 1)),
        (_move_past((label.left(), label.right()), horizontal, -1), 0),
        (0, _move_past((label.top(), label.bottom()), vertical, -1)),
    ]
    for dx, dy in sorted(offsets, key=lambda offset: abs(offset[0]) + abs(offset[1])):
        moved = label.translated(dx, dy)
        if frame.contains(moved):
            return moved.topLeft()
    return QPointF(x, y)


class ForegroundLabelLayout:
    """Place requested labels beside the symbols after each camera or viewport change."""

    def __init__(self):
        self._symbols = {}
        self._labels = {}

    def track_symbol(self, name, point, radius):
        """Store a symbol's world anchor and screen radius."""
        self._symbols[name] = point, radius

    def track_label(self, name, actor, offset):
        """Keep the preferred screen offset for a label that avoids symbols."""
        self._labels[name] = actor, offset

    def forget_actor(self, name):
        """Stop considering an actor removed from the scene."""
        self._symbols.pop(name, None)
        self._labels.pop(name, None)

    def place_on_render(self, renderer, _event):
        """Use the current camera and text extents before the foreground is drawn."""
        if not self._labels:
            return
        coordinate = vtkCoordinate()
        coordinate.SetCoordinateSystemToWorld()

        def screen_anchor(point):
            coordinate.SetValue(*point)
            return coordinate.GetComputedDoubleDisplayValue(renderer)

        symbols = []
        for point, radius in self._symbols.values():
            x, y = screen_anchor(point)
            symbols.append(QRectF(x - radius, y - radius, 2 * radius, 2 * radius))
        frame = QRectF(*renderer.GetOrigin(), *renderer.GetSize())
        dpi = renderer.GetRenderWindow().GetDPI()
        text_renderer = vtkTextRenderer.GetInstance()
        for actor, preferred in self._labels.values():
            bounds = [0, 0, 0, 0]
            if not text_renderer.GetBoundingBox(actor.GetTextProperty(), actor.GetInput(), bounds, dpi):
                continue
            left, right, bottom, top = bounds
            x, y = screen_anchor(actor.GetPosition())
            offset = preferred
            if frame.contains(QPointF(x, y)):
                label = QRectF(x + preferred[0] + left, y + preferred[1] + bottom, right - left + 1, top - bottom + 1)
                start = label_position(label, frame, symbols)
                offset = round(start.x() - x - left), round(start.y() - y - bottom)
            if actor.GetDisplayOffset() != offset:
                actor.SetDisplayOffset(*offset)
