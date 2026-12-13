"""Display registered scans and hand completed mark clicks to the active pane."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QLabel, QToolTip, QVBoxLayout, QWidget

from .render_surface import mount_render_view
from .scene import Scene
from .selection import MarkSelection, click_key, marks_in_rectangle, nearest_mark
from .viewport_prompt import ViewportPrompt

__all__ = ["View3D"]


@dataclass(frozen=True)
class CameraState:
    """Viewpoint and lens settings retained for an inactive scene."""

    position: tuple
    angle: float
    parallel_scale: float
    parallel_projection: bool
    clipping: tuple


@dataclass(frozen=True)
class ActorCameraFit:
    """Fit the bounds of a newly displayed actor at the requested view angle."""

    actor: str
    angle: float


@dataclass(frozen=True)
class PointerRay:
    """The ray under the viewport pointer in the displayed coordinate frame."""

    origin: np.ndarray
    direction: np.ndarray
    up: np.ndarray


class View3D(QWidget):
    """Own the native canvas, pick gestures, and actor updates."""

    def __init__(self, parent=None, *, axes_options=None, axes_size=None, receive_mark=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._layout = layout
        self.caption = QLabel("")
        self.caption.setObjectName("muted")
        self.caption.setWordWrap(True)
        layout.addWidget(self.caption)
        self._axes_options = axes_options or {}
        self._axes_size = axes_size
        self._receive_mark = receive_mark
        self._displayed = None
        self._render_deferred = False
        self._render_depth = 0
        self.plotter = None
        self.axes = None
        self.scene = None
        self.selection = None
        self._build_plotter(layout)

    def _build_plotter(self, layout):
        # Camera interaction and scene updates already request rendering.
        self.plotter = mount_render_view(self, layout, self._configure_plotter,
                                         name="Main 3D", auto_update=False)
        if self.plotter is None:
            self.axes = self.scene = self.selection = None

    def _configure_plotter(self, plotter):
        self.plotter = plotter
        self._set_axes()
        plotter.installEventFilter(self)
        self.scene = Scene(plotter)
        self.selection = MarkSelection(plotter, self._selection_target, self._click,
                                       self._select_region, self._escape, projection=self._projection)

    def mount_controls(self, widget, *, visible):
        """Put a presentation's controls above the canvas."""
        self._layout.insertWidget(0, widget)
        widget.setVisible(visible)

    def mount_prompt(self, widget, *, visible):
        """Mount an interactive notice over the current canvas."""
        canvas = self.plotter if self.plotter is not None else self
        prompt = ViewportPrompt(canvas, widget)
        widget.setVisible(visible)
        return prompt

    def clear_picking(self):
        """Forget the active selection when a presentation leaves the canvas."""
        self._displayed = None
        self.cancel_selection()
        if self.plotter is not None:
            self.plotter.disable_picking()

    def cancel_selection(self):
        """Forget a pointer gesture begun on the previous scene."""
        if self.selection is not None:
            self.selection.cancel()

    def configure_view(self, axes_options, axes_size, receive_mark):
        """Set the presentation's orientation marker and click recipient."""
        self._axes_options = axes_options
        self._axes_size = axes_size
        self._receive_mark = receive_mark
        if self.plotter is not None:
            self._set_axes()

    def _set_axes(self):
        self.axes = self.plotter.add_axes(**self._axes_options)
        self._size_axes(self.plotter.size())
        window = self.plotter.ren_win
        for renderer in window.GetRenderers():
            if renderer.HasViewProp(self.axes):
                window.SetNumberOfLayers(max(3, window.GetNumberOfLayers()))
                renderer.SetLayer(2)
                break

    def pick_points(self, picker):
        """Enable point picking supplied by the active presentation."""
        if self.plotter is not None:
            self.plotter.enable_point_picking(callback=picker, show_message=False, use_picker=True,
                                              show_point=False, tolerance=0.01)

    def ray_through(self, world):
        """Return the camera ray through a picked point, for hit-based tools."""
        state = self.camera_state()
        if state is None:
            return None
        eye, target, up = (np.asarray(vector, dtype=np.float64) for vector in state.position)
        direction = np.asarray(world, dtype=np.float64) - eye
        length = float(np.linalg.norm(direction))
        if length == 0.0:
            direction = target - eye
            length = float(np.linalg.norm(direction)) or 1.0
        return PointerRay(eye, direction / length, up)

    def pointer_ray(self):
        """Get the camera ray under the current pointer, including parallel views."""
        plotter = self.plotter
        if plotter is None:
            return None
        renderer = plotter.renderer
        x, y = plotter.iren.interactor.GetEventPosition()
        near, far = (self._world_point(renderer, x, y, depth) for depth in (0.0, 1.0))
        direction = far - near
        length = np.linalg.norm(direction)
        if not np.isfinite(length) or length == 0:
            return None
        return PointerRay(near, direction / length, np.asarray(plotter.camera.GetViewUp()))

    @staticmethod
    def _world_point(renderer, x, y, depth):
        renderer.SetDisplayPoint(x, y, depth)
        renderer.DisplayToWorld()
        point = np.asarray(renderer.GetWorldPoint())
        return point[:3] / point[3] if point[3] else point[:3]

    def draw(self, data, overlays=()):
        """Draw the current scene, applying its requested camera fit."""
        if self.scene is not None:
            self._displayed = data.content
            self.scene.draw(data, overlays)
            self.render()

    def restyle(self, data):
        """Change the actors while retaining the camera."""
        if self.scene is not None:
            self._displayed = data.content
            if self.scene.restyle(data):
                self.render()

    def focus_at(self, point, *, half_extent=None):
        """Fit the visible scene around an explicitly chosen feature."""
        if self.scene is not None:
            if half_extent is None:
                self.scene.focus_at(point)
            else:
                self.scene.focus_at(point, half_extent)
            self.render()

    def update_geometry(self, data, *, camera=None):
        """Apply scene actors and the requested viewpoint before drawing once."""
        if self.scene is None:
            return
        if data is not None:
            self._displayed = data.content
            self.scene.update(data)
        if isinstance(camera, ActorCameraFit):
            self._fit_actor(camera)
        elif camera is not None:
            self._set_camera(camera)
        self.render()

    def draw_overlays(self, lines, *, render=True):
        """Draw only overlay actors and keep the current camera."""
        if self.scene is not None:
            self.scene.draw_overlay(lines)
            if render:
                self.render()

    def camera_state(self):
        """Capture the current viewpoint if the renderer is available."""
        if self.plotter is None:
            return None
        camera = self.plotter.camera
        return CameraState(tuple(map(tuple, self.plotter.camera_position)), camera.GetViewAngle(),
                           camera.GetParallelScale(), bool(camera.GetParallelProjection()), camera.clipping_range)

    def restore_camera(self, state):
        """Restore the viewpoint of a previously displayed scene."""
        self._set_camera(state)
        self.render()

    def _set_camera(self, state):
        camera = self.plotter.camera
        camera.SetViewAngle(state.angle)
        camera.SetParallelScale(state.parallel_scale)
        camera.SetParallelProjection(state.parallel_projection)
        self.plotter.camera_position = state.position
        camera.clipping_range = state.clipping

    def _fit_actor(self, request):
        actor = self.plotter.actors.get(request.actor)
        if actor is None:
            return
        self.plotter.camera.SetViewAngle(request.angle)
        self.plotter.camera_position = self.plotter.get_default_cam_pos()
        self.plotter.renderer.reset_camera(bounds=actor.GetBounds(), render=False)

    def render(self):
        """Request drawing, coalescing requests inside one view update."""
        if self._render_depth:
            self._render_deferred = True
        elif self.plotter is not None:
            self.plotter.render()

    def close_canvas(self):
        """Release the canvas after removing it from presentation commands."""
        plotter, self.plotter = self.plotter, None
        self._displayed = self.scene = self.axes = self.selection = None
        if plotter is not None:
            plotter.close()

    @contextmanager
    def rendering_held(self):
        """Present the completed edit in one render."""
        self._render_depth += 1
        try:
            yield
        finally:
            self._render_depth -= 1
            if not self._render_depth and self._render_deferred:
                self._render_deferred = False
                self.render()

    def _size_axes(self, size):
        if self._axes_size is not None and self.axes is not None and size.width() > 0 and size.height() > 0:
            side = min(self._axes_size, size.width(), size.height())
            self.plotter.renderer.axes_widget.SetViewport(0, 0, side / size.width(), side / size.height())

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if watched is self.plotter:
            if event.type() == QEvent.Resize:
                self._size_axes(event.size())
            elif event.type() == QEvent.ToolTip and self._show_mark_tooltip(event):
                return True
        return super().eventFilter(watched, event)

    def _show_mark_tooltip(self, event):
        focus = self._selection_target()
        if focus is None:
            return False
        tips = {target.key: target.tooltip for target in focus.targets if target.tooltip}
        if not tips:
            return False
        key = self._mark_at(event.pos(), focus.targets)
        if key in tips:
            QToolTip.showText(event.globalPos(), tips[key], self.plotter)
            return True
        return False

    def _selection_target(self):
        shown = self._displayed
        return shown if shown is not None and any((shown.on_pick, shown.on_context, shown.on_region, shown.on_escape)) else None

    def _click(self, position, focus, pressed_key, button, modifiers):
        scene = self._selection_target()
        if scene is None or self._receive_mark is None:
            return
        projection, size = self._projection()
        key = click_key(focus, scene, pressed_key, projection, size, (position.x(), position.y()))
        if key is None:
            return
        open_actions = any(target.key == key and target.open_actions for target in scene.targets)
        if (button == Qt.RightButton or open_actions) and scene.on_context is not None:
            global_point = self.plotter.mapToGlobal(position.toPoint())
            self._receive_mark(lambda: scene.on_context(key, global_point))
        elif scene.on_pick is not None:
            self._receive_mark(lambda: scene.on_pick(key, modifiers))

    def _mark_at(self, position, targets):
        projection, size = self._projection()
        return nearest_mark(targets, projection, size, (position.x(), position.y()))

    def _select_region(self, rectangle, focus, modifiers):
        if self._selection_target() is not focus or self._receive_mark is None:
            return
        projection, size = self._projection()
        targets = marks_in_rectangle(focus.targets, projection, size, rectangle.getCoords())
        self._receive_mark(lambda: focus.on_region(targets, modifiers))

    def _escape(self, focus):
        if self._selection_target() is focus and self._receive_mark is not None:
            self._receive_mark(focus.on_escape)

    def _projection(self):
        renderer = self.plotter.renderer
        camera_matrix = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(
            renderer.GetTiledAspectRatio(), -1, 1)
        projection = np.array([[camera_matrix.GetElement(row, column) for column in range(4)] for row in range(4)])
        size = (self.plotter.width(), self.plotter.height())
        return projection, size
