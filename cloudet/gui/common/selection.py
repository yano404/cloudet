"""Select only the projected marks reached by a click."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, Qt, Signal

from .scene_content import PickTarget

# Pointer movement in Qt pixels allowed between the press and release.
CLICK_MOVEMENT_PIXELS = 4
# Screen distance in Qt pixels within which a mark can be selected.
MARK_RADIUS_PIXELS = 10


class MarkSelection(QObject):
    """Let VTK handle all pointer events before delivering a completed click."""

    clicked = Signal(QPointF, object, object)

    def __init__(self, plotter, current_target, on_click):
        super().__init__(plotter)
        self.current_target = current_target
        self._press = None
        # VTK must finish the release before a selection can replace its actors.
        self.clicked.connect(on_click, Qt.QueuedConnection)
        plotter.installEventFilter(self)

    def cancel(self):
        """Forget any pointer gesture begun on an earlier set of marks."""
        self._press = None

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        kind = event.type()
        if kind in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
            target = self.current_target()
            button = event.button()
            supported = target is not None and (button == Qt.LeftButton or
                                                 (button == Qt.RightButton and target.on_context is not None))
            self._press = (event.position(), target, button) if supported else None
        elif kind == QEvent.MouseMove and self._press is not None:
            if (event.position() - self._press[0]).manhattanLength() > CLICK_MOVEMENT_PIXELS:
                self.cancel()
        elif kind == QEvent.MouseButtonRelease:
            press = self._press
            self.cancel()
            if press is not None and event.button() == press[2] and (
                    event.position() - press[0]).manhattanLength() <= CLICK_MOVEMENT_PIXELS:
                self.clicked.emit(event.position(), press[1], press[2])
        return super().eventFilter(watched, event)


def nearest_mark(marks, projection, size, pointer):
    """Find a projected mark within reach, ordered by priority, distance and depth."""
    best, chosen = (float("inf"), float("inf"), float("inf")), None
    for mark in marks:
        target = mark if isinstance(mark, PickTarget) else PickTarget(*mark)
        positions = np.asarray(target.points, float).reshape(-1, 3)
        if not len(positions):
            continue
        clip = positions @ projection[:, :3].T + projection[:, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            device = clip[:, :3] / clip[:, 3, None]
        visible = (clip[:, 3] > 0) & (np.abs(device[:, 2]) <= 1)
        screen = (device[:, :2] * [1, -1] + 1) * (np.asarray(size) / 2)
        offset = screen - pointer
        distances = np.where(visible, np.sum(offset ** 2, axis=1), np.inf)
        depths = device[:, 2]
        if target.connected and len(positions) > 1:
            between, between_depths = _distance_to_segments(screen, offset, visible, depths)
            distances = np.concatenate((distances, between))
            depths = np.concatenate((depths, between_depths))
        if target.filled and len(positions) >= 3 and np.all(visible):
            depth = _depth_inside_face(screen, depths, pointer)
            if depth is not None:
                distances = np.append(distances, 0.)
                depths = np.append(depths, depth)
        index = int(np.argmin(distances))
        score = (target.priority, distances[index], depths[index])
        if distances[index] < MARK_RADIUS_PIXELS ** 2 and score < best:
            best, chosen = score, target.key
    return chosen


def _distance_to_segments(screen, start_offset, visible, depths):
    direction = np.diff(screen, axis=0)
    length_squared = np.sum(direction * direction, axis=1)
    along = -np.sum(start_offset[:-1] * direction, axis=1)
    fraction = np.clip(np.divide(along, length_squared, out=np.zeros_like(along), where=length_squared > 0), 0, 1)
    distance = np.sum((start_offset[:-1] + fraction[:, None] * direction) ** 2, axis=1)
    return np.where(visible[:-1] & visible[1:], distance, np.inf), depths[:-1] + fraction * np.diff(depths)



def _depth_inside_face(screen, depths, pointer):
    # A convex face is a fan of triangles. Interpolate its screen-space depth at the pointer.
    origin = screen[0]
    offset = np.asarray(pointer) - origin
    for index in range(1, len(screen) - 1):
        first, second = screen[index] - origin, screen[index + 1] - origin
        determinant = first[0] * second[1] - first[1] * second[0]
        if determinant == 0:
            continue
        weight_a = (offset[0] * second[1] - offset[1] * second[0]) / determinant
        weight_b = (first[0] * offset[1] - first[1] * offset[0]) / determinant
        weight_origin = 1 - weight_a - weight_b
        if min(weight_origin, weight_a, weight_b) >= 0:
            return weight_origin * depths[0] + weight_a * depths[index] + weight_b * depths[index + 1]
    return None
