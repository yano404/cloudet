"""Prepare and display scans with an optional placement for each cloud."""

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic

import numpy as np

from cloudet.gui.project_state import WorkInputs
from cloudet.data.scan_colours import scan_colour
from cloudet.data.scan_projects import placed_display_key, read_display_clouds

from .jobs import JobPurpose, RequestOptions
from .scene import SceneData
from .scene_content import CameraFit, REGISTERED_CAPTION_PREFIX, SceneContent


@dataclass(frozen=True)
class _CloudRead:
    root: Path
    scan_ids: tuple[str, ...]
    configuration: tuple[float, int, str, int]
    request: WorkInputs
    scene: object
    started: float = field(default_factory=monotonic, compare=False)


class PlacedScans:
    """Keep the selected scene, its display clouds and the initial fit request."""

    def __init__(self, viewport, state, queue, *, display_cache, workspace, is_visible, can_cache, preferences, status, status_now):
        self.viewport = viewport
        self.state = state
        self.queue = queue
        self.is_visible = is_visible
        self.can_cache = can_cache
        self.preferences = preferences
        self.status = status
        self.status_now = status_now
        self.content = None
        self._display_cache = display_cache
        self.scans_shown: tuple[str, ...] = ()
        self._purpose = f"display:{workspace}"
        self._failures = {}
        self.overlay_lines = []
        self._fit_when_ready = False
        self._selection = object()
        self.reads = queue.latest(
            JobPurpose.DISPLAY_POINTS, self._read_clouds, self._read_done,
            options=RequestOptions(
                current=self._read_is_current,
                remember=self._remember_clouds,
                report_as=f"{workspace.title()} 3D point read",
            ),
        )

    @property
    def points(self):
        """Return cached scan arrays that match the current display settings."""
        configuration = self._configuration()
        return {scan: points for scan, (key, points) in self._display_cache.items() if key == configuration}

    def _configuration(self):
        return placed_display_key(self.preferences.view)

    def refresh_display(self):
        """Request the current scene's clouds at the changed display resolution."""
        if self.is_visible() and self.viewport.scene is not None:
            self._request_clouds()
            self.redraw()

    def _failed_clouds(self, configuration):
        return {scan: reason for (key, scan), reason in self._failures.items() if key == configuration}

    def registered(self):
        """Return the placements in the current project view."""
        return dict(self.state.view.transforms)

    def colour(self, scan_id: str) -> str:
        """Return the scan's stable display colour."""
        return scan_colour(scan_id, self.state.view.scans.ids())

    def show_focus(self, content, *, preserve_scene=False):
        """Open a scene, or change visibility within the currently selected scene."""
        self._set_focus(content, preserve_scene)
        self.redraw()

    @contextmanager
    def replacing_focus(self):
        """Clear the old scene only when its replacement still needs to load."""
        self._set_focus(None, preserve_scene=False)
        try:
            yield
        finally:
            if self.content is None:
                self.redraw()

    def _set_focus(self, content, preserve_scene):
        if self.is_visible():
            self.viewport.cancel_selection()
        if not preserve_scene:
            self._selection = object()
            self._failures.clear()
            self.overlay_lines = []
            self._fit_when_ready = content is not None and content.fit is CameraFit.SCENE
        self.content = replace(content, fit=CameraFit.KEEP) if content is not None and self._fit_when_ready else content
        content = self.content or SceneContent()
        placed = content.transforms or self.registered()
        self.scans_shown = tuple(scan for scan in content.scans if content.own_axes or scan in placed)
        if self.viewport.scene is not None:
            self._request_clouds()

    def set_overlay_lines(self, lines):
        """Display the section lines without moving the camera."""
        self.overlay_lines = [np.asarray(line, float) for line in lines]
        if self.is_visible():
            self.viewport.draw_overlays(self.overlay_lines)

    def restyle(self, content):
        """Update marks or styles without reading scan clouds or changing the camera."""
        self.content = content
        if self.is_visible():
            self.viewport.cancel_selection()
            self._set_caption()
            data = self._scene_data()
            displayed = self.viewport.restyle(data)
            if displayed is not data.content:
                self._set_caption(displayed)

    def _request_clouds(self):
        configuration = self._configuration()
        points = self.points
        failures = self._failed_clouds(configuration)
        missing = tuple(scan for scan in self.scans_shown if scan not in points and scan not in failures)
        if not missing:
            previous = self.reads.wanted
            self.reads.cancel()
            if previous is not None and self.is_visible():
                self.status("", started=previous.started)
            return
        view = self.state.view
        request = self.state.request(self._purpose, missing, (configuration,))
        job = _CloudRead(view.root, missing, configuration, request, self._selection)
        requested = self.reads.request(job)
        if self.is_visible():
            self.status(f"Reading display points for {len(missing)} scans …", started=requested.started)

    def _read_is_current(self, job):
        return self.queue.accepts(job.request, lambda: (self._configuration(),))

    def _read_clouds(self, job):
        catalog = self.state.view.scans
        points = self.points
        failures = self._failed_clouds(job.configuration)
        scans = tuple(catalog.get(scan) for scan in job.scan_ids if scan not in points and scan not in failures)
        cache = self.can_cache()
        return lambda context: read_display_clouds(job.root, scans, job.configuration, cache=cache,
                                                   cancelled=context.cancelled, retiring=context.retiring)

    def _remember_clouds(self, job, result):
        if job.configuration != self._configuration():
            return
        self._display_cache.update({scan: (job.configuration, points) for scan, points in result.points.items()})
        if job.scene is self._selection:
            self._failures.update({(job.configuration, scan): reason for scan, reason in result.failures.items()})

    def _read_done(self, job, worker):
        if worker.error is None:
            failures = self._failed_clouds(job.configuration)
            warning = " · ".join(f"{scan}: {failures[scan]}" for scan in job.scan_ids if scan in failures)
        else:
            warning = str(worker.error)
            self._failures.update({(job.configuration, scan): warning for scan in job.scan_ids})
        if not self.is_visible():
            return
        self.status_now("Drawing the display points …", started=job.started)
        self.redraw()
        message = None if self.content is None else self.content.display_result
        if warning:
            self.status(" · ".join(filter(None, (f"Display points not read · {warning}", message))), started=job.started)
        else:
            self.status(message or f"Display points ready · {len(self.scans_shown)} scans", started=job.started)

    def clear_project(self):
        """Forget the active selection, all placements and their cached display contents."""
        self.reads.cancel()
        self._display_cache.clear()
        self.show_focus(None)

    def pause_loading(self):
        """Stop reading hidden scans and keep the arrays already loaded."""
        self.reads.cancel(stop_running=True)

    def _set_caption(self, displayed=None):
        if not self.state.view.scans:
            self.viewport.caption.setText("scans shown: 0")
            return
        content = displayed if displayed is not None else self.content
        label = content.label if content is not None else ", ".join(self.scans_shown) or "select a row to see it here"
        prefix = REGISTERED_CAPTION_PREFIX if content is None else content.caption_prefix
        if prefix == REGISTERED_CAPTION_PREFIX and not self.state.view.transforms:
            if content is None or not content.transforms:
                prefix = ""
        self.viewport.caption.setText(prefix + label)

    def _scene_data(self):
        content = self.content or SceneContent(fit=CameraFit.KEEP)
        return SceneData(content, self.scans_shown, self.points, content.transforms or self.registered(), self.colour)

    def redraw(self):
        """Present the current scene and use the initial fit once geometry is ready."""
        if not self.is_visible():
            return
        self._set_caption()
        if self.viewport.scene is None:
            return
        data = self._scene_data()
        if self._fit_when_ready and self._ready_to_fit(data):
            data = replace(data, content=replace(data.content, fit=CameraFit.SCENE))
            self._fit_when_ready = False
        displayed = self.viewport.draw(data, self.overlay_lines)
        if displayed is not data.content:
            self._set_caption(displayed)

    def _ready_to_fit(self, data):
        failures = self._failed_clouds(self._configuration())
        complete = all(scan in data.points or scan in failures for scan in data.scans)
        return complete and (bool(data.content.points) or any(scan in data.points for scan in data.scans))
