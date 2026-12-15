"""Open the scan cloud and manage its display and Pick index."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
from time import monotonic
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject

from cloudet.core.neighbors import VoxelHashGrid, resolve_display_backend
from cloudet.data.cloud_identity import CloudSource, capture_cloud_source
from cloudet.data.display_points import prepare_display_points
from cloudet.data.spatial_cache import display_key, load_voxel_grid, save_voxel_grid
from cloudet.gui.common.jobs import JobPurpose, RequestOptions
from cloudet.gui.common.errors import UserError, report_exception


@dataclass(frozen=True)
class OpenCloud:
    """The cloud and display points read for a scan and a display configuration."""

    points: np.ndarray
    display: np.ndarray
    display_key: tuple
    grid: VoxelHashGrid | None
    source: CloudSource


@dataclass(frozen=True, eq=False)
class _DisplayJob:
    points: np.ndarray
    configuration: tuple
    source: CloudSource | None
    cache: Path

    def compute(self, context):
        return prepare_display_points(
            self.cache, self.source, len(self.points), lambda: self.points, self.configuration,
            should_stop=context.cancelled,
        ).points


def read_cloud_for_browser(source: Path, cache: Path, configuration: tuple, pick_radius: float) -> OpenCloud:
    """Read the cloud, its display and its cached index before showing the scan."""
    cloud_source = capture_cloud_source(source)
    points = cloud_source.read_points()
    display = prepare_display_points(cache, cloud_source, len(points), lambda: points, configuration).points
    cell_size = VoxelHashGrid.cell_size_for_radius(pick_radius)
    grid = load_voxel_grid(cache, points, cloud_source, cell_size)
    cloud_source.require_same_cloud()
    return OpenCloud(points, display, configuration, grid, cloud_source)


class _GridJob:
    """A spatial index wanted for one cloud array at one cell size."""

    __slots__ = ("points", "cell_size", "source", "cache", "started")

    def __init__(self, points: np.ndarray, cell_size: float, source: CloudSource | None, cache: Path):
        self.points = points
        self.cell_size = float(cell_size)
        self.source = source
        self.cache = cache
        self.started = monotonic()

    def __eq__(self, other):
        return (isinstance(other, _GridJob) and other.points is self.points and other.cell_size == self.cell_size
                and other.source == self.source and other.cache == self.cache)

    def __hash__(self):
        return hash((id(self.points), self.cell_size, self.source, self.cache))

    def __repr__(self):
        return f"_GridJob({len(self.points):,} pts, cell={self.cell_size:g})"


def _build_index(job, cancelled):
    """Read a matching index or build one for the captured cloud."""
    if job.source:
        grid = load_voxel_grid(job.cache, job.points, job.source, job.cell_size, should_stop=cancelled)
        if grid is not None:
            return grid, True
    if cancelled():
        raise InterruptedError("building the spatial index was stopped")
    grid = VoxelHashGrid(job.points, cell_size=job.cell_size)
    if not cancelled():
        _save_index(job, grid, cancelled)
    return grid, False


def _save_index(job, grid, cancelled):
    if job.source:
        try:
            save_voxel_grid(job.cache, grid, job.source, should_stop=cancelled)
        except Exception as error:
            report_exception(error, "saving the spatial index")


class CloudAccess(QObject):
    """Publish the opened cloud and resources derived from it."""

    def __init__(self, page, on_grid_cache_read):
        super().__init__(page)
        self.page = page
        self.on_grid_cache_read = on_grid_cache_read
        self._grid_jobs = page.window().job_queue.latest(
            JobPurpose.PICK_INDEX, lambda job: lambda context: _build_index(job, context.cancelled), self._on_grid_built,
            options=RequestOptions(
                current=lambda job: job == self._grid_job(),
                discarded=self._discard_grid,
                report_as="spatial index",
            ),
        )
        self._grid_results: dict[_GridJob, Future] = {}
        self._display_jobs = page.window().job_queue.latest(
            JobPurpose.DISPLAY_POINTS, lambda job: job.compute, self._display_ready,
            options=RequestOptions(current=self._display_current, report_as="Mark display points"),
        )

    def refresh_display(self):
        """Prepare display points off-thread after a local preference changes."""
        state = self.page.state
        if len(state.full_points) and state.base_display_xyz is None:
            request = _DisplayJob(state.full_points, display_key(state.view_settings),
                                  state.cloud_source, self.page.scans.scan_cache_dir())
            self._display_jobs.request(request)
        else:
            state.view_inputs_changed()

    def _display_current(self, request):
        state = self.page.state
        return request.points is state.full_points and request.configuration == display_key(state.view_settings)

    def _display_ready(self, request, worker):
        if worker.error is not None:
            self.page.window().status(str(worker.error), workspace="mark")
            return
        self.page.state.attach_to_cloud(request.points, display=worker.result, display_key=request.configuration)

    def has_pick_index(self) -> bool:
        """Whether the open scan has a spatial index at the current Pick radius."""
        return self._grid_ready(self._grid_job())

    def load_cloud(self, *, prepared: OpenCloud | Exception | None = None):
        """Adopt the scan's points and show completion after the viewer has synced."""
        path = self.page.state.cloud_edit_path.strip()
        if not path:
            raise UserError("No scan cloud selected")
        if not Path(path).exists():
            raise FileNotFoundError(path)
        self.page.window().status(f"loading {path} ...", workspace="mark")
        if isinstance(prepared, Exception):
            raise prepared
        if prepared is None:
            source = capture_cloud_source(path)
            self.page.state.replace_cloud(source.read_points(), path=path, source=source)
        else:
            prepared.source.require_same_cloud()
            self.page.state.replace_cloud(prepared.points, path=path, display=prepared.display,
                                           display_key=prepared.display_key, grid=prepared.grid, source=prepared.source)
        backend = resolve_display_backend(
            self.page.state.view_settings.display_downsample_backend
        )
        self.page.face.show_uv_for_selection()

        def loaded() -> None:
            self.page.window().status(
                f"loaded {len(self.page.state.full_points):,} points "
                f"(displaying {self.page.state.display_point_count:,} via {backend})", workspace="mark"
            )
            if prepared is not None and prepared.grid is not None:
                self.page.window().status("spatial index ready (cached)", workspace="mark")

        self.page.state.after_view_sync(loaded)
        self.page.browser.sync_action_states()

    def finish_background(self) -> None:
        """Cancel requests for display points and the index as the project closes."""
        self._display_jobs.cancel()
        self.cancel_grid_build()
        for outcome in self._grid_results.values():
            outcome.cancel()
        self._grid_results.clear()

    def cancel_grid_build(self) -> None:
        """Cancel the index request so a result for the previous cloud is discarded."""
        self._grid_jobs.cancel()

    def _discard_grid(self, job):
        outcome = self._grid_results.pop(job, None)
        if outcome is not None:
            outcome.cancel()

    def _grid_job(self) -> _GridJob:
        state = self.page.state
        cell_size = VoxelHashGrid.cell_size_for_radius(state.settings.detection.local_radius_mm)
        return _GridJob(state.full_points, cell_size, state.cloud_source, self.page.scans.scan_cache_dir())

    def _grid_ready(self, job: _GridJob) -> bool:
        return self.page.state.grid is not None and self.page.state.grid.cell_size == job.cell_size

    def schedule_grid_build(self) -> None:
        """Start a background spatial index after a cloud is opened (multi-scan)."""
        if len(self.page.state.full_points) == 0:
            return
        job = self._grid_job()
        if self._grid_ready(job):
            return
        if self.on_grid_cache_read is not None:
            self.on_grid_cache_read()
        self._request_grid(job)
        self.page.window().status(
            f"building spatial index in background "
            f"({len(job.points):,} pts, cell={job.cell_size:.1f} mm) ...", workspace="mark", started=job.started
        )

    def _request_grid(self, job) -> Future:
        outcome = self._grid_results.setdefault(job, Future())
        self._grid_jobs.request(job)
        return outcome

    def _on_grid_built(self, job: _GridJob, worker) -> None:
        error = worker.error
        outcome = self._grid_results.pop(job)
        if error is not None:
            self.page.window().status(f"spatial index failed: {type(error).__name__}: {error}", workspace="mark", started=job.started)
            outcome.set_exception(UserError(f"spatial index failed: {error}"))
            return
        grid, cached = worker.result
        if not self.page.state.attach_to_cloud(job.points, grid=grid):
            outcome.cancel()
            return  # built for a cloud that is no longer open
        self.page.window().status("spatial index ready (cached)" if cached else "spatial index ready",
                                  workspace="mark", started=job.started)
        outcome.set_result(grid)

    def grid_steps(self):
        """Read the current index or await the build requested for this scan."""
        job = self._grid_job()
        if self._grid_ready(job):
            return self.page.state.grid
        if self.on_grid_cache_read is not None and job not in self._grid_results:
            self.on_grid_cache_read()
        outcome = self._request_grid(job)
        self.page.window().status(
            f"building spatial index ({len(job.points):,} pts, cell={job.cell_size:.1f} mm) — please wait ...",
            workspace="mark"
        )
        return (yield outcome)

    def prepare_display_points(self) -> np.ndarray:
        """Provide the current base display points, reading or decimating as needed."""
        if self.page.state.base_display_xyz is not None:
            return self.page.state.base_display_xyz
        state = self.page.state
        points = state.full_points
        configuration = display_key(state.view_settings)

        def report_decimation(count):
            backend = resolve_display_backend(state.view_settings.display_downsample_backend)
            self.page.window().status(f"decimating {count:,} points for display ({backend}) ...", workspace="mark")

        def publish(displayed):
            state.attach_to_cloud(points, display=displayed, display_key=configuration)

        result = prepare_display_points(
            self.page.scans.scan_cache_dir(), state.cloud_source, len(points), lambda: points,
            configuration, on_decimate=report_decimation, on_computed=publish,
        )
        if result.cached:
            publish(result.points)
            self.page.window().status("display ready (cached)", workspace="mark")
        return state.base_display_xyz
