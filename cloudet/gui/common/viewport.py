"""Display registered scans and hand completed mark clicks to the active pane."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from cloudet.data.project_state import WorkInputs
from cloudet.data.scan_projects import read_display_clouds
from cloudet.data.settings import ViewSettings

from .one_at_a_time import OneAtATime
from .workers import ComputeWorker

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


class View3D(QWidget):
    """Show a registered point scene, displaying only the latest requested view."""

    def __init__(self, win, parent=None):
        super().__init__(parent)
        self.win = win
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.caption = QLabel("")
        self.caption.setObjectName("muted")
        self.caption.setWordWrap(True)
        layout.addWidget(self.caption)
        self.plotter = None
        self.axes = None
        self.scene = None
        self.selection = None
        self._build_plotter(layout)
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
            self.axes = self.plotter.add_axes(interactive=False, label_size=(0.32, 0.14))
            self._size_axes(self.plotter.size())
            window = self.plotter.ren_win
            for renderer in window.GetRenderers():
                if renderer.HasViewProp(self.axes):
                    window.SetNumberOfLayers(max(3, window.GetNumberOfLayers()))
                    renderer.SetLayer(2)
                    break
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

    @property
    def focus(self):
        """Return the current scene's observable geometry and styles."""
        return None if self.content is None else self.content.inspect()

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
        if self.scene is not None:
            self.scene.draw_overlay(self.overlay_lines)
            self.plotter.render()

    def _size_axes(self, size):
        if self.axes is not None and size.width() > 0 and size.height() > 0:
            side = min(AXES_SIZE, size.width(), size.height())
            self.plotter.renderer.axes_widget.SetViewport(0, 0, side / size.width(), side / size.height())

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if watched is self.plotter and event.type() == QEvent.Resize:
            self._size_axes(event.size())
        return super().eventFilter(watched, event)

    def _selection_target(self):
        return self.content if self.on_pick is not None else None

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
        if self.scene is not None:
            self.scene.restyle(self._view_data())

    @property
    def scans_shown(self):
        return self.win.project_state.view.visible_scans

    def show_scans(self, scan_ids: list) -> None:
        """Show the selected scans for which this view has a placement."""
        content = self.content or SceneContent()
        placed = content.transforms or self.registered()
        self.win.project_state.update(visible_scans=tuple(scan for scan in scan_ids if content.own_axes or scan in placed))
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
        worker = ComputeWorker(lambda: read_display_clouds(job.root, scans, job.settings, cache=cache), self)
        worker.finished.connect(lambda: self._read_done(worker, job))
        worker.finished.connect(worker.deleteLater)
        self.worker = worker
        worker.start()

    def _read_done(self, worker, job) -> None:
        self.worker = None
        wanted = self._jobs.done(job)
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
        self.caption.setText(label if content is not None and content.comparison is not None else f"registered · {label}")

    def _view_data(self):
        content = self.content or SceneContent(fit=CameraFit.KEEP)
        return SceneData(content, self.scans_shown, self.points, content.transforms or self.registered(), self.colour)

    def redraw(self):
        """Paint the scene and its section lines from the current view."""
        self._set_caption()
        if self.scene is not None:
            self.scene.draw(self._view_data(), self.overlay_lines)
