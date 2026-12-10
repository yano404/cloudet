"""Prepare and display scans with an optional placement for each cloud."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from cloudet.data.project_state import WorkInputs
from cloudet.data.scan_projects import read_display_clouds
from cloudet.data.settings import ViewSettings
from cloudet.register.face_gap import default_colour

from .jobs import JobPurpose
from .scene import SceneData
from .scene_content import CameraFit, SceneContent


@dataclass(frozen=True)
class _CloudRead:
    root: Path
    scan_ids: tuple[str, ...]
    settings: ViewSettings
    request: WorkInputs


class PlacedScans:
    """Keep the selected scene, its display clouds and the initial fit request."""

    def __init__(self, viewport, state, queue, *, is_visible, can_cache, status, status_now):
        self.viewport = viewport
        self.state = state
        self.queue = queue
        self.is_visible = is_visible
        self.can_cache = can_cache
        self.status = status
        self.status_now = status_now
        self.content = None
        self.points = {}
        self._colours = {}
        self._failures = {}
        self.overlay_lines = []
        self._fit_when_ready = False
        self.reads = queue.latest(
            JobPurpose.DISPLAY_POINTS, self._read_clouds, self._read_done,
            current=self._read_is_current, report_as="Register 3D point read",
        )

    @property
    def on_pick(self):
        """Return the selected scene's click handler, if there is one."""
        return None if self.content is None else self.content.on_pick

    @property
    def scans_shown(self):
        """Return the visible, placed scan IDs."""
        return self.state.view.visible_scans

    def registered(self):
        """Return the placements in the current project view."""
        return dict(self.state.view.transforms)

    def colour(self, scan_id: str) -> str:
        """Return the scan's stable display colour."""
        if scan_id not in self._colours:
            self._colours[scan_id] = default_colour(scan_id, self.state.view.scans.ids())
        return self._colours[scan_id]

    def show_focus(self, content, *, preserve_scene=False):
        """Open a scene, or change visibility within the currently selected scene."""
        self.viewport.cancel_selection()
        if not preserve_scene:
            self._failures.clear()
            self.overlay_lines = []
            self._fit_when_ready = content is not None and content.fit is CameraFit.SCENE
        self.content = replace(content, fit=CameraFit.KEEP) if content is not None and self._fit_when_ready else content
        content = self.content or SceneContent()
        placed = content.transforms or self.registered()
        self.state.update(visible_scans=tuple(scan for scan in content.scans if content.own_axes or scan in placed))
        if self.viewport.scene is None:
            self._set_caption()
            return
        self._request_clouds()
        self.redraw()

    def set_overlay_lines(self, lines):
        """Display the section lines without moving the camera."""
        self.overlay_lines = [np.asarray(line, float) for line in lines]
        if self.is_visible():
            self.viewport.draw_overlays(self.overlay_lines)

    def restyle(self, content):
        """Update marks or styles without reading scan clouds or changing the camera."""
        self.viewport.cancel_selection()
        self.content = content
        self._set_caption()
        if self.is_visible():
            self.viewport.restyle(self._scene_data())

    def _request_clouds(self):
        missing = tuple(scan for scan in self.scans_shown if scan not in self.points and scan not in self._failures)
        if not missing:
            self.reads.cancel()
            return
        view = self.state.view
        request = self.state.request("display", missing, (view.settings.view,))
        self.reads.request(_CloudRead(view.root, missing, view.settings.view, request))

    def _read_is_current(self, job):
        return self.queue.accepts(job.request, lambda: (self.state.view.settings.view,))

    def _read_clouds(self, job):
        catalog = self.state.view.scans
        scans = tuple(catalog.get(scan) for scan in job.scan_ids)
        cache = self.can_cache()
        self.status(f"Reading display points for {len(scans)} scans …")
        return lambda _cancelled: read_display_clouds(job.root, scans, job.settings, cache=cache)

    def _read_done(self, job, worker):
        if worker.error is None:
            self.points.update(worker.result.points)
            failures = worker.result.failures
            self._failures.update(failures)
            warning = " · ".join(f"{scan}: {reason}" for scan, reason in failures.items())
        else:
            warning = str(worker.error)
            self._failures.update(dict.fromkeys(job.scan_ids, warning))
        self.status_now("Drawing the display points …")
        self.redraw()
        message = None if self.content is None else self.content.display_result
        if warning:
            self.status(" · ".join(filter(None, (f"Display points not read · {warning}", message))))
        else:
            self.status(message or f"Display points ready · {len(self.scans_shown)} scans")

    def clear_project(self):
        """Forget the active selection, all placements and their cached display contents."""
        self.reads.cancel()
        self.points.clear()
        self._colours.clear()
        self.show_focus(None)

    def _set_caption(self):
        content = self.content
        label = content.label if content is not None else ", ".join(self.scans_shown) or "select a row to see it here"
        prefix = "registered · " if content is None else content.caption_prefix
        self.viewport.caption.setText(prefix + label)

    def _scene_data(self):
        content = self.content or SceneContent(fit=CameraFit.KEEP)
        return SceneData(content, self.scans_shown, self.points, content.transforms or self.registered(), self.colour)

    def redraw(self):
        """Present the current scene and use the initial fit once geometry is ready."""
        self._set_caption()
        if not self.is_visible() or self.viewport.scene is None:
            return
        data = self._scene_data()
        if self._fit_when_ready and self._ready_to_fit(data):
            data = replace(data, content=replace(data.content, fit=CameraFit.SCENE))
            self._fit_when_ready = False
        self.viewport.draw(data, self.overlay_lines)

    def _ready_to_fit(self, data):
        complete = all(scan in self.points or scan in self._failures for scan in data.scans)
        return complete and (bool(data.content.points) or any(scan in self.points for scan in data.scans))
