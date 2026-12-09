"""Display registered scans and hand completed mark clicks to the active pane."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from cloudet.data.project_state import WorkInputs
from cloudet.data.scan_projects import read_display_clouds
from cloudet.data.settings import ViewSettings

from .one_at_a_time import OneAtATime
from .workers import ComputeWorker

from .render_surface import make_embedded_vtk_view, render_while_visible
from .scene import Scene, SceneData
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
        try:
            # Scene changes and VTK camera interactions already request rendering.
            self.plotter = make_embedded_vtk_view(self, auto_update=False)
            render_while_visible(self.plotter)
            layout.addWidget(self.plotter, 1)
            self.plotter.set_background("white")
            self.axes = self.plotter.add_axes(interactive=False, label_size=(0.32, 0.14))
            self._size_axes(self.plotter.size())
            window = self.plotter.ren_win
            for renderer in window.GetRenderers():
                if renderer.HasViewProp(self.axes):
                    # Keep the orientation widget above the screen-space and 3D marks.
                    window.SetNumberOfLayers(max(3, window.GetNumberOfLayers()))
                    renderer.SetLayer(2)
                    break
            self.plotter.installEventFilter(self)
            self.scene = Scene(self.plotter)
            self.selection = MarkSelection(self.plotter, self._selection_target, self._click)
        except Exception as error:  # noqa: BLE001 - a window without 3D still works (said)
            layout.addWidget(QLabel(f"3D view not available: {error}"), 1)
        self.colours: dict = {}
        self.overlay_lines: list = []  # polylines over the focus (a face Review's section lines)
        self.on_pick = None
        self.points: dict = {}  # scan -> display points (exported frame)
        self.focus: dict | None = None
        self._jobs = OneAtATime(self._start_read)
        self.worker = None

    def registered(self) -> dict:
        """Return the placements in the current project view."""
        return dict(self.win.project_state.view.transforms)

    def colour(self, scan_id: str) -> str:
        """Return the scan's stable display colour."""
        from cloudet.register.face_gap import default_colour

        if scan_id not in self.colours:
            self.colours[scan_id] = default_colour(scan_id, [scan.id for scan in self.win.scans.scans])
        return self.colours[scan_id]

    def show_focus(self, spec: dict | None) -> None:
        """Replace the current scene and request the selected display clouds."""
        if self.selection is not None:
            self.selection.cancel()
        self.focus = spec
        self.on_pick = (spec or {}).get("on_pick")
        self.overlay_lines = []
        self.show_scans(list((spec or {}).get("scans", [])))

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
        return self.focus if self.on_pick is not None else None

    def _click(self, position, focus):
        if self.focus is not focus or self.on_pick is None or self.win.closed:
            return
        renderer = self.plotter.renderer
        camera_matrix = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(
            renderer.GetTiledAspectRatio(), -1, 1)
        projection = np.array([[camera_matrix.GetElement(row, column) for column in range(4)] for row in range(4)])
        size = (self.plotter.width(), self.plotter.height())
        key = nearest_mark(focus.get("click_marks", ()), projection, size, (position.x(), position.y()))
        if key is not None:
            self.win.guard(lambda: self.on_pick(key))

    def restyle(self, spec):
        """Update the current mark selection without moving or uploading clouds."""
        if self.selection is not None:
            self.selection.cancel()
        previous, self.focus = self.focus, spec
        self.on_pick = spec.get("on_pick")
        self._set_caption()
        if self.scene is not None:
            self.scene.restyle(self._view_data(), previous, self.overlay_lines)

    @property
    def scans_shown(self):
        return self.win.project_state.view.visible_scans

    def show_scans(self, scan_ids: list) -> None:
        """Show the selected scans for which this view has a placement."""
        options = self.focus or {}
        placed = options.get("transforms") or self.registered()
        self.win.project_state.update(visible_scans=tuple(scan for scan in scan_ids if options.get("own") or scan in placed))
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
        self.win.status((self.focus or {}).get("display_result", f"Display points ready · {len(self.scans_shown)} scans"))

    def clear_project(self) -> None:
        self._jobs.cancel()
        self.points, self.colours, self.focus = {}, {}, None
        self.win.project_state.update(visible_scans=())
        self.on_pick = None
        if self.selection is not None:
            self.selection.cancel()
        self.redraw()

    def _set_caption(self):
        label = (self.focus.get("label", "") if self.focus else
                 ", ".join(self.scans_shown) or "select a row to see it here")
        self.caption.setText(label if (self.focus or {}).get("comparison") else f"registered · {label}")

    def _view_data(self):
        spec = self.focus or {}
        return SceneData(spec, self.scans_shown, self.points, spec.get("transforms") or self.registered(), self.colour)

    def redraw(self):
        """Paint the scene and its section lines from the current view."""
        self._set_caption()
        if self.scene is not None:
            self.scene.draw(self._view_data(), self.overlay_lines)
