"""Select only the projected marks reached by a click."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRect, Qt, Signal
from PySide6.QtWidgets import QRubberBand, QToolTip

from .scene_content import PickTarget

# Pointer movement in Qt pixels allowed between the press and release.
CLICK_MOVEMENT_PIXELS = 4
# Screen distance in Qt pixels within which a mark can be selected.
MARK_RADIUS_PIXELS = 10


def region_modifier(modifiers):
    """Recognize the selection modifier used for rectangles in plots and 3D."""
    return bool(modifiers & (Qt.ControlModifier | Qt.MetaModifier))


def selected_marks(current, hits, modifiers, *, rectangle=False):
    """Replace the selection, or use Shift to toggle a click or add a rectangle."""
    hits = set(hits)
    if not modifiers & Qt.ShiftModifier:
        return hits
    return set(current) | hits if rectangle else set(current) ^ hits


@dataclass(frozen=True)
class _Press:
    position: QPointF
    scene: object
    button: Qt.MouseButton
    projection: np.ndarray
    size: tuple[int, int]


class MarkSelection(QObject):
    """Let VTK handle all pointer events before delivering a completed click."""

    clicked = Signal(QPointF, object, object, object, object)
    region = Signal(object, object, object)
    escaped = Signal(object)

    def __init__(self, plotter, current_target, on_click, on_region=None, on_escape=None, *, projection):
        super().__init__(plotter)
        self.current_target = current_target
        self.projection = projection
        self._press = None
        self._rectangle = None
        self._rubber = None
        # VTK must finish the release before a selection can replace its actors.
        self.clicked.connect(on_click, Qt.QueuedConnection)
        if on_region is not None:
            self.region.connect(on_region, Qt.QueuedConnection)
        if on_escape is not None:
            self.escaped.connect(on_escape, Qt.QueuedConnection)
        plotter.installEventFilter(self)

    def cancel(self):
        """Forget any pointer gesture begun on an earlier set of marks."""
        self._press = None
        self._rectangle = None
        if self._rubber is not None:
            self._rubber.hide()

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        kind = event.type()
        if kind == QEvent.KeyPress and event.key() == Qt.Key_Escape and self._escape():
            return True
        if self._select_rectangle(watched, event):
            return True
        if kind in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
            target = self.current_target()
            button = event.button()
            supported = target is not None and (button == Qt.LeftButton or
                                                 (button == Qt.RightButton and target.on_context is not None))
            self._press = _Press(event.position(), target, button, *self.projection()) if supported else None
        elif kind == QEvent.MouseMove and self._press is not None:
            if (event.position() - self._press.position).manhattanLength() > CLICK_MOVEMENT_PIXELS:
                self.cancel()
        elif kind == QEvent.MouseButtonRelease:
            press = self._press
            self.cancel()
            if press is not None and event.button() == press.button and (
                    event.position() - press.position).manhattanLength() <= CLICK_MOVEMENT_PIXELS:
                self._emit_click(press, event)
        return super().eventFilter(watched, event)

    def _emit_click(self, press, event):
        pointer = press.position.x(), press.position.y()
        key = nearest_mark(press.scene.targets, press.projection, press.size, pointer)
        if key is not None:
            self.clicked.emit(event.position(), press.scene, key, press.button, event.modifiers())

    def _escape(self):
        if self._rectangle is not None:
            self.cancel()
            return True
        focus = self.current_target()
        if focus is not None and getattr(focus, "on_escape", None) is not None:
            self.cancel()
            self.escaped.emit(focus)
            return True
        return False

    def _select_rectangle(self, watched, event):
        kind = event.type()
        if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton and region_modifier(event.modifiers()):
            focus = self.current_target()
            if focus is not None and getattr(focus, "on_region", None) is not None:
                self._rectangle = (_Press(event.position(), focus, event.button(), *self.projection()),
                                   event.modifiers())
                return True
        if self._rectangle is None:
            return False
        press, modifiers = self._rectangle
        anchor = press.position
        if kind == QEvent.MouseMove:
            if self._rubber is None:
                self._rubber = QRubberBand(QRubberBand.Rectangle, watched)
            self._rubber.setGeometry(QRect(anchor.toPoint(), event.position().toPoint()).normalized())
            self._rubber.show()
            return True
        if kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            bounds = QRect(anchor.toPoint(), event.position().toPoint()).normalized()
            self.cancel()
            if (event.position() - anchor).manhattanLength() > CLICK_MOVEMENT_PIXELS:
                projection, size = self.projection()
                targets = marks_in_rectangle(press.scene.targets, projection, size, bounds.getCoords())
                self.region.emit(targets, press.scene, modifiers)
            else:
                self._emit_click(press, event)
            return True
        return False


class SceneSelection(QObject):
    """Deliver pointer gestures to the marks in the scene currently displayed."""

    def __init__(self, plotter, displayed_scene, receiver):
        super().__init__(plotter)
        self._plotter = plotter
        self._displayed_scene = displayed_scene
        self._receiver = receiver
        self._gesture = MarkSelection(
            plotter, self._selection_target, self._click, self._select_region, self._escape,
            projection=self._projection,
        )

    def cancel_gesture(self):
        """Forget a pointer gesture begun before the scene changed."""
        self._gesture.cancel()

    def show_tooltip(self, event):
        """Explain the visible mark under the pointer, when it has help."""
        focus = self._selection_target()
        if focus is None:
            return False
        tips = {target.key: target.tooltip for target in focus.targets if target.tooltip}
        if not tips:
            return False
        key = self._mark_at(event.pos(), focus.targets)
        if key in tips:
            QToolTip.showText(event.globalPos(), tips[key], self._plotter)
            return True
        return False

    def hovered_marks(self, position):
        """Find the highlightable outline using the same hit test as a click."""
        scene = self._selection_target()
        if scene is None:
            return ()
        candidates = tuple(target for target in scene.targets if target.highlight_on_hover)
        if not candidates:
            return ()
        key = self._mark_at(position, candidates)
        return tuple(target for target in candidates if target.key == key)

    def _selection_target(self):
        shown = self._displayed_scene()
        if shown is not None and any((shown.on_pick, shown.on_context, shown.on_region, shown.on_escape)):
            return shown
        return None

    def _click(self, position, focus, pressed_key, button, modifiers):
        deliver = self._receiver()
        scene = self._selection_target()
        if scene is None or deliver is None:
            return
        projection, size = self._projection()
        key = click_key(focus, scene, pressed_key, projection, size, (position.x(), position.y()))
        if key is None:
            return
        open_actions = any(target.key == key and target.open_actions for target in scene.targets)
        if (button == Qt.RightButton or open_actions) and scene.on_context is not None:
            global_point = self._plotter.mapToGlobal(position.toPoint())
            deliver(lambda: scene.on_context(key, global_point))
        elif scene.on_pick is not None:
            deliver(lambda: scene.on_pick(key, modifiers))

    def _mark_at(self, position, targets):
        projection, size = self._projection()
        return nearest_mark(targets, projection, size, (position.x(), position.y()))

    def _select_region(self, targets, focus, modifiers):
        deliver = self._receiver()
        if self._selection_target() is not focus or deliver is None:
            return
        deliver(lambda: focus.on_region(targets, modifiers))

    def _escape(self, focus):
        deliver = self._receiver()
        if self._selection_target() is focus and deliver is not None:
            deliver(focus.on_escape)

    def _projection(self):
        renderer = self._plotter.renderer
        camera_matrix = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(
            renderer.GetTiledAspectRatio(), -1, 1)
        projection = np.array([[camera_matrix.GetElement(row, column) for column in range(4)] for row in range(4)])
        size = (self._plotter.width(), self._plotter.height())
        return projection, size


def _projected_marks(positions, projection, size):
    clip = positions @ projection[:, :3].T + projection[:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        device = clip[:, :3] / clip[:, 3, None]
    visible = (clip[:, 3] > 0) & (np.abs(device[:, 2]) <= 1)
    screen = (device[:, :2] * [1, -1] + 1) * (np.asarray(size) / 2)
    return screen, visible, device[:, 2]


def marks_in_rectangle(marks, projection, size, bounds):
    """Find the visible, selectable marks inside a completed screen rectangle."""
    left, top, right, bottom = bounds
    selected = []
    for mark in marks:
        if not mark.region_selectable:
            continue
        screen, visible, _ = _projected_marks(np.asarray(mark.points).reshape(-1, 3), projection, size)
        inside = ((screen[:, 0] >= left) & (screen[:, 0] <= right) &
                  (screen[:, 1] >= top) & (screen[:, 1] <= bottom))
        if np.any(visible & inside):
            selected.append(mark.key)
    return tuple(dict.fromkeys(selected))


def nearest_mark(marks, projection, size, pointer):
    """Find a projected mark within reach, ordered by priority, distance and depth."""
    best, chosen = (float("inf"), float("inf"), float("inf")), None
    for mark in marks:
        target = mark if isinstance(mark, PickTarget) else PickTarget(*mark)
        positions = np.asarray(target.points, float).reshape(-1, 3)
        if not len(positions):
            continue
        if target.contains_world is not None:
            score = _surface_score(target, positions, pointer, projection, size)
        else:
            score = _mark_score(target, _projected_marks(positions, projection, size), pointer)
        if score is not None and score < best:
            best, chosen = score, target.key
    return chosen


def click_key(pressed, shown, pressed_key, projection, size, pointer):
    """Keep a queued click through a redraw only when it still hits the same action."""
    if shown is None or (shown.on_pick, shown.on_context) != (pressed.on_pick, pressed.on_context):
        return None
    key = nearest_mark(shown.targets, projection, size, pointer)
    return key if key == pressed_key else None


def _mark_score(target, projected, pointer):
    screen, visible, depths = projected
    depth = (_depth_inside_face(screen, depths, pointer)
             if target.filled and len(screen) >= 3 and np.all(visible) else None)
    offset = screen - pointer
    distances = np.where(visible, np.sum(offset ** 2, axis=1), np.inf)
    if target.connected and len(screen) > 1:
        between, between_depths = _distance_to_segments(screen, offset, visible, depths)
        distances = np.concatenate((distances, between))
        depths = np.concatenate((depths, between_depths))
    if depth is not None:
        distances = np.append(distances, 0.)
        depths = np.append(depths, depth)
    index = int(np.argmin(distances))
    if distances[index] < MARK_RADIUS_PIXELS ** 2:
        return target.priority, distances[index], depths[index]
    return None


def _surface_score(target, positions, pointer, projection, size):
    if len(positions) < 3:
        return None
    origin = positions[0]
    normal = np.cross(positions[1] - origin, positions[-1] - origin)
    device = (np.asarray(pointer) * 2 / size - 1) * [1, -1]
    # Intersect the viewing ray with the plane before testing the editable cells.
    # The ray can hit a visible cell even when the surrounding plane is clipped.
    clip_ray = np.array([[*device, 0., 1.], [0., 0., 1., 0.]])
    try:
        world_origin, world_step = np.linalg.solve(projection, clip_ray.T).T
    except np.linalg.LinAlgError:
        return None
    plane_offset = origin @ normal
    along_ray = world_step[:3] @ normal - world_step[3] * plane_offset
    if along_ray == 0:
        return None
    depth = (world_origin[3] * plane_offset - world_origin[:3] @ normal) / along_ray
    if not -1 <= depth <= 1:
        return None
    world = world_origin + depth * world_step
    if world[3] <= 0 or not target.contains_world(world[:3] / world[3]):
        return None
    return target.priority, 0., depth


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
