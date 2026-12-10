"""Display registered scans and hand completed mark clicks to the active pane."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from cloudet.data.project_state import WorkInputs
from cloudet.data.scan_projects import read_display_clouds
from cloudet.data.settings import ViewSettings

from .jobs import JobPurpose
from .one_at_a_time import OneAtATime

from .render_surface import make_embedded_vtk_view, render_while_visible
from .errors import report_exception
from .scene import Scene, SceneData
from .scene_content import CameraFit, SceneContent
from .selection import MarkSelection, nearest_mark

__all__ = ["View3D"]

# Side length in Qt pixels for the orientation marker.
AXES_SIZE = 120


@dataclass(frozen=True)
class _CloudRead:
    root: Path
    scan_ids: tuple[str, ...]
    settings: ViewSettings
    request: WorkInputs


@dataclass(frozen=True)
class CameraState:
    """Viewpoint and lens settings retained for an inactive scene."""

    position: tuple
    angle: float
    parallel_scale: float
    parallel_projection: bool
    clipping: tuple


class View3D(QWidget):
    """Show a registered point scene, displaying only the latest requested view."""

    def __init__(self, win, parent=None):
        super().__init__(parent)
        self.win = win
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._layout = layout
        self.caption = QLabel("")
        self.caption.setObjectName("muted")
        self.caption.setWordWrap(True)
        layout.addWidget(self.caption)
        self.workspace = "register"
        self._cameras = {}
        self._mark_page = None
        self._mark_picker = None
        self._mark_content = SceneContent(fit=CameraFit.KEEP)
        self._render_deferred = False
        self._render_depth = 0
        self.plotter = None
        self.axes = None
        self.scene = None
        self.selection = None
        self._build_plotter(layout)
        self._default_camera = self.camera_state()
        self.colours = {}
        self.overlay_lines = []
        self.points = {}
        self.content: SceneContent | None = None
        self._jobs = OneAtATime(self._start_read)
        self.worker = None

    def _build_plotter(self, layout):
        try:
            # Camera interaction and scene updates already request rendering.
            self.plotter = make_embedded_vtk_view(self, auto_update=False)
            render_while_visible(self.plotter)
            layout.addWidget(self.plotter, 1)
            self.plotter.set_background("white")
            self._set_axes()
            self.plotter.installEventFilter(self)
            self.scene = Scene(self.plotter)
            self.selection = MarkSelection(self.plotter, self._selection_target, self._click)
        except Exception as error:
            if not isinstance(error, (ImportError, OSError)):
                report_exception(error, "Register 3D initialization")
            if self.plotter is not None:
                plotter, self.plotter = self.plotter, None
                layout.removeWidget(plotter)
                try:
                    plotter.close()
                except Exception as cleanup_error:
                    report_exception(cleanup_error, "Register 3D cleanup")
                finally:
                    plotter.deleteLater()
            self.axes = self.scene = self.selection = None
            layout.addWidget(QLabel(f"3D view not available: {error}"), 1)

    def attach_mark_controls(self, widget, pick):
        """Use Mark's controls above the same canvas used by Register."""
        self._mark_page, self._mark_picker = widget, pick
        self._layout.insertWidget(0, widget)
        widget.setVisible(self.workspace == "mark")
        if self.workspace == "mark":
            self._start_mark_picker()

    def select_workspace(self, workspace):
        """Keep each workspace's scene and camera on the fixed native canvas."""
        if self.workspace == workspace:
            return
        previous, self.workspace = self.workspace, workspace
        self.caption.setVisible(workspace != "mark")
        if self._mark_page is not None:
            self._mark_page.setVisible(workspace == "mark")
        if self.plotter is None:
            return
        if previous in ("mark", "register"):
            self._cameras[previous] = self.camera_state()
        self.selection.cancel()
        self.plotter.disable_picking()
        if workspace == "measure":
            return
        self._set_axes()
        if workspace == "mark":
            self._start_mark_picker()
            self.scene.draw_overlay(())
            self._draw_mark()
        if workspace in self._cameras:
            self.restore_camera(self._cameras[workspace])
        elif workspace == "mark":
            self.restore_camera(self._default_camera)

    def _set_axes(self):
        options = {} if self.workspace == "mark" else {"interactive": False, "label_size": (0.32, 0.14)}
        self.axes = self.plotter.add_axes(**options)
        self._size_axes(self.plotter.size())
        window = self.plotter.ren_win
        for renderer in window.GetRenderers():
            if renderer.HasViewProp(self.axes):
                window.SetNumberOfLayers(max(3, window.GetNumberOfLayers()))
                renderer.SetLayer(2)
                break

    def _start_mark_picker(self):
        if self.plotter is not None and self._mark_picker is not None:
            self.plotter.enable_point_picking(callback=self._mark_picker, show_message=False, use_picker=True,
                                              show_point=False, tolerance=0.01)

    def update_mark(self, content):
        """Draw Mark's supplied geometry without refitting its camera."""
        previous = self._mark_content
        self._mark_content = content
        if (self.workspace == "mark" and self.scene is not None
                and (previous.clouds, previous.meshes, previous.labels) != (content.clouds, content.meshes, content.labels)):
            self._draw_mark()

    def _draw_mark(self):
        self.scene.update(SceneData(self._mark_content, (), {}, {}, self.colour))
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
        camera = self.plotter.camera
        camera.SetViewAngle(state.angle)
        camera.SetParallelScale(state.parallel_scale)
        camera.SetParallelProjection(state.parallel_projection)
        self.plotter.camera_position = state.position
        camera.clipping_range = state.clipping
        self.render()

    def fit_actor(self, name, angle):
        """Fit a newly opened scan using its base cloud's bounds."""
        actor = self.plotter.actors.get(name)
        if actor is None:
            return
        self.plotter.camera.SetViewAngle(angle)
        self.plotter.camera_position = self.plotter.get_default_cam_pos()
        self.plotter.renderer.reset_camera(bounds=actor.GetBounds(), render=False)
        self.render()

    def reset_camera(self):
        """Fit the scene's current bounds."""
        if self.plotter is not None:
            self.plotter.reset_camera(render=False)
            self.render()

    def render(self):
        """Request drawing, coalescing requests inside one view update."""
        if self._render_depth:
            self._render_deferred = True
        elif self.plotter is not None:
            self.plotter.render()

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

    @property
    def on_pick(self):
        """Return the scene's active click handler, if there is one."""
        return None if self.content is None else self.content.on_pick

    def registered(self) -> dict:
        """Return the placements in the current project view."""
        return dict(self.win.project_state.view.transforms)

    def colour(self, scan_id: str) -> str:
        """Return the scan's stable display colour."""
        from cloudet.register.face_gap import default_colour

        if scan_id not in self.colours:
            self.colours[scan_id] = default_colour(scan_id, [scan.id for scan in self.win.scans.scans])
        return self.colours[scan_id]

    def show_focus(self, content: SceneContent | None) -> None:
        """Replace the scene and request its display clouds."""
        if self.selection is not None:
            self.selection.cancel()
        self.content = content
        self.overlay_lines = []
        self.show_scans(() if content is None else content.scans)

    def set_overlay_lines(self, lines) -> None:
        """Display the section lines without moving the camera."""
        self.overlay_lines = [np.asarray(line, float) for line in lines]
        if self.scene is not None and self.workspace == "register":
            self.scene.draw_overlay(self.overlay_lines)
            self.plotter.render()

    def _size_axes(self, size):
        if self.workspace == "register" and self.axes is not None and size.width() > 0 and size.height() > 0:
            side = min(AXES_SIZE, size.width(), size.height())
            self.plotter.renderer.axes_widget.SetViewport(0, 0, side / size.width(), side / size.height())

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if watched is self.plotter and event.type() == QEvent.Resize:
            self._size_axes(event.size())
        return super().eventFilter(watched, event)

    def _selection_target(self):
        return self.content if self.workspace == "register" and self.on_pick is not None else None

    def _click(self, position, focus):
        if self.content is not focus or self.on_pick is None or self.win.closed:
            return
        renderer = self.plotter.renderer
        camera_matrix = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(
            renderer.GetTiledAspectRatio(), -1, 1)
        projection = np.array([[camera_matrix.GetElement(row, column) for column in range(4)] for row in range(4)])
        size = (self.plotter.width(), self.plotter.height())
        key = nearest_mark(focus.targets, projection, size, (position.x(), position.y()))
        if key is not None:
            self.win.guard(lambda: self.on_pick(key))

    def restyle(self, content: SceneContent):
        """Apply new marks or styles with their existing camera and scan clouds."""
        if self.selection is not None:
            self.selection.cancel()
        self.content = content
        self._set_caption()
        if self.scene is not None and self.workspace == "register":
            self.scene.restyle(self._view_data())

    @property
    def scans_shown(self):
        return self.win.project_state.view.visible_scans

    def show_scans(self, scan_ids: list) -> None:
        """Show the selected scans for which this view has a placement."""
        content = self.content or SceneContent()
        placed = content.transforms or self.registered()
        self.win.project_state.update(visible_scans=tuple(scan for scan in scan_ids if content.own_axes or scan in placed))
        if self.scene is None:
            self._set_caption()
            return
        missing = tuple(scan for scan in self.scans_shown if scan not in self.points)
        if missing:
            settings = self.win.settings.view
            request = self.win.project_state.request("display", missing, (settings,))
            self._jobs.request(_CloudRead(self.win.project_root, missing, settings, request))
        else:
            self._jobs.cancel()
        self.redraw()

    def _start_read(self, job) -> None:
        if not self.win.project_state.accepts(job.request):
            self._jobs.cancel()
            self._jobs.done(job)
            return
        catalog = {scan.id: scan for scan in self.win.scans.scans}
        scans = tuple(catalog[scan_id] for scan_id in job.scan_ids)
        cache = not self.win.read_only

        self.win.status(f"Reading display points for {len(scans)} scans …")
        self.worker = self.win.job_queue.launch(
            JobPurpose.DISPLAY_POINTS,
            lambda _cancelled: read_display_clouds(job.root, scans, job.settings, cache=cache),
            lambda worker: self._read_done(worker, job),
        )

    def _read_done(self, worker, job) -> None:
        self.worker = None
        wanted = self._jobs.done(job)
        if worker.error is not None and not isinstance(worker.error, (OSError, ValueError, MemoryError)):
            report_exception(worker.error, "Register 3D point read")
        if (not wanted or self.win.closed or self.win.settings.view != job.settings
                or not self.win.project_state.accepts(job.request)):
            return
        if worker.error is not None:
            self.win.status(f"display points not read: {worker.error}")
            return
        self.points.update(worker.result)
        self.win.status_now("Drawing the display points …")
        self.redraw()
        message = None if self.content is None else self.content.display_result
        self.win.status(message or f"Display points ready · {len(self.scans_shown)} scans")

    def clear_project(self) -> None:
        self._jobs.cancel()
        self.points, self.colours, self.content = {}, {}, None
        self.win.project_state.update(visible_scans=())
        if self.selection is not None:
            self.selection.cancel()
        self.redraw()

    def _set_caption(self):
        content = self.content
        label = content.label if content is not None else ", ".join(self.scans_shown) or "select a row to see it here"
        prefix = "registered · " if content is None else content.caption_prefix
        self.caption.setText(prefix + label)

    def _view_data(self):
        content = self.content or SceneContent(fit=CameraFit.KEEP)
        return SceneData(content, self.scans_shown, self.points, content.transforms or self.registered(), self.colour)

    def redraw(self):
        """Paint the scene and its section lines from the current view."""
        self._set_caption()
        if self.scene is not None and self.workspace == "register":
            self.scene.draw(self._data_for_draw(), self.overlay_lines)

    def _data_for_draw(self):
        data = self._view_data()
        content = data.content
        if content.fit is not CameraFit.SCENE:
            return data
        ready = (bool(data.scans or content.points) and all(scan in data.points for scan in data.scans))
        if ready:
            self.content = replace(content, fit=CameraFit.KEEP)
            return data
        # Keep the initial fit on the request until all its visible geometry arrives.
        return replace(data, content=replace(content, fit=CameraFit.KEEP))
