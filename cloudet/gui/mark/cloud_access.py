"""Open the scan cloud and manage its display and Pick index."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtWidgets import QFileDialog, QMessageBox

from cloudet.core.array_backend import set_default_backend
from cloudet.core.neighbors import VoxelHashGrid, display_xyz, resolve_display_backend
from cloudet.core.plyio import read_ply_xyz
from cloudet.data.spatial_cache import display_key, load_display_xyz, load_voxel_grid, save_display_xyz, save_voxel_grid
from cloudet.data.store import load_manifest, load_settings
from cloudet.gui.common.errors import UserError, report_exception
from cloudet.gui.common.one_at_a_time import OneAtATime
from cloudet.gui.common.workers import Worker


@dataclass(frozen=True)
class OpenCloud:
    """The cloud and display points read for a scan and a display configuration."""

    points: np.ndarray
    display: np.ndarray
    display_key: tuple
    grid: VoxelHashGrid | None


def read_cloud_for_browser(source: Path, cache: Path, configuration: tuple, pick_radius: float) -> OpenCloud:
    """Read the cloud, its display and its cached index before showing the scan."""
    points = read_ply_xyz(source)
    voxel, limit, backend = configuration
    options = dict(voxel_size=voxel, max_points=limit, backend=backend)
    display = load_display_xyz(cache, len(points), source, **options)
    if display is None:
        display = display_xyz(points, voxel, limit, backend=backend)
        save_display_xyz(cache, display, source, len(points), **options)
    cell = VoxelHashGrid.cell_size_for_radius(pick_radius)
    grid = load_voxel_grid(cache, points, source, cell)
    return OpenCloud(points, display, configuration, grid)


class _GridJob:
    """A spatial index wanted for one cloud array at one cell size."""

    __slots__ = ("points", "cell", "source", "cache")

    def __init__(self, points: np.ndarray, cell: float, source: str, cache: Path):
        self.points = points
        self.cell = float(cell)
        self.source = source
        self.cache = cache

    def __eq__(self, other):
        return (isinstance(other, _GridJob) and other.points is self.points and other.cell == self.cell
                and other.source == self.source and other.cache == self.cache)

    def __hash__(self):
        return hash((id(self.points), self.cell, self.source, self.cache))

    def __repr__(self):
        return f"_GridJob({len(self.points):,} pts, cell={self.cell:g})"


class _GridWorker(Worker):
    """Build a :class:`VoxelHashGrid` off the UI thread; always reports once."""

    built = Signal(object, object, bool, object)  # job, grid, cache hit, error

    def __init__(self, job: _GridJob, *, background_cache: bool, parent=None):
        super().__init__(parent)
        self.job = job
        self.background_cache = background_cache

    def stop(self) -> None:
        """A build is one call and cannot be stopped; its result is dropped."""

    def run(self) -> None:
        job = self.job
        try:
            grid = None
            if self.background_cache and job.source:
                grid = load_voxel_grid(job.cache, job.points, job.source, job.cell)
            if grid is not None:
                self.built.emit(job, grid, True, None)
                return
            grid = VoxelHashGrid(job.points, cell_size=job.cell)
        except Exception as error:
            report_exception(error, "spatial index")
            self.built.emit(job, None, False, error)
            return
        if self.background_cache:
            _save_index(job, grid)
        self.built.emit(job, grid, False, None)


def _save_index(job, grid):
    if job.source:
        try:
            save_voxel_grid(job.cache, grid, job.source)
        except Exception as error:
            report_exception(error, "saving the spatial index")


class CloudAccess(QObject):
    """Publish the opened cloud and resources derived from it."""

    def __init__(self, win, view, on_grid_cache_read):
        super().__init__(win)
        self.win = win
        self.view = view
        self.on_grid_cache_read = on_grid_cache_read
        self._grid_jobs = OneAtATime(self._start_grid_thread)
        self._grid_thread = None
        self._grid_error = ""
        self._grid_results: dict[_GridJob, Future] = {}

    def has_pick_index(self) -> bool:
        """Whether the open scan has a spatial index at the current Pick radius."""
        return self._grid_ready(self._grid_job())

    def update_project_labels(self):
        """Refresh the PROJECT card's labels (project, open scan, drawn points)."""
        if self.view.project_label is None:
            return
        resolved = str(self.win.project_dir.resolve())
        label = self.win.scans_panel.ms_project_label() or self.win.project_dir.name
        self.view.project_label.setText(label)
        self.view.project_label.setToolTip(resolved)
        # the open scan's cloud (the SOURCE card is hidden)
        meta = str(self.win.project_root.resolve())
        cloud = Path(self.source_cloud_path()).name if self.source_cloud_path() else ""
        if len(self.win.full_points):
            meta = (
                f"{cloud}\n"
                f"{len(self.win.full_points):,} pts loaded  |  {self.win.display_point_count:,} displayed"
            )
        elif cloud:
            meta = f"{cloud}\nindex only — Open to load the PLY"
        self.view.project_meta_label.setText(meta)
        self.view.project_meta_label.setToolTip(resolved)
        self.win.setWindowTitle(f"cloudet - {label}")

    def browse_project(self):
        path = QFileDialog.getExistingDirectory(
            self.win,
            "Open or create project folder",
            str(self.win.project_dir),
        )
        if not path:
            return
        self._set_project_dir(Path(path))

    def _set_project_dir(self, path: Path):
        path = Path(path).expanduser()
        if path.resolve() == self.win.project_dir.resolve():
            self.win.status(f"project already set to {path}")
            return
        unsaved = self.win.unsaved_scan_ids()
        if unsaved:
            answer = QMessageBox.question(
                self.win,
                "Switch project?",
                f"Unsaved groups ({', '.join(unsaved[:6])}) will be lost.\n"
                "Save All first if you need them.\n\n"
                f"Switch to:\n{path}",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        if not self.win.scans_panel.confirm_drop_faces(f"Save them before switching to {path}?"):
            return
        if not self.win.scans_panel.confirm_drop_reduction(f"Save them before switching to {path}?"):
            return
        if not self.win.scans_panel.confirm_drop_markers(f"Export them before switching to {path}?"):
            return

        path.mkdir(parents=True, exist_ok=True)
        with self.win.batch_view_updates():  # prepared and drawn once, for the new project
            self.view.reset_scan_view()
            self.win.set_work_dir(path)
            self.win.settings = load_settings(self.win.project_dir, warn=self.win.status)
            set_default_backend(self.win.settings.detection.compute_backend)
            self.win.settings_panel.write_form()
            self.win.view_inputs_changed()  # the display settings may differ
            self.win.attach_to_cloud(self.win.full_points, grid=None)  # cell size may differ

            # Prefer the cloud recorded in the new project's manifest when present.
            manifest = load_manifest(self.win.project_dir)
            src = (manifest or {}).get("source", {}).get("path", "")
            if src:
                self.win.set_cloud_source(src)

            self.win.scans_panel.ms_setup(self.win.project_dir)  # new model
            self.win.after_view_sync(self.update_project_labels)  # counts what is drawn
            self.win.refresh_status_default()

    def browse_cloud(self):
        path, _ = QFileDialog.getOpenFileName(
            self.win, "Select point cloud", "",
            "Point clouds (*.ply);;All files (*)",
        )
        if path:
            self.win.set_cloud_source(path)

    def load_cloud(self, *, ensure_grid: bool | None = None, prepared: OpenCloud | Exception | None = None):
        path = self.win.cloud_edit_path.strip()
        if not path:
            raise UserError("no cloud file selected (Browse...)")
        if not Path(path).exists():
            raise FileNotFoundError(path)
        self.win.status(f"loading {path} ...")
        if isinstance(prepared, Exception):
            raise prepared
        if prepared is None:
            self.win.pump()
            self.win.replace_cloud(read_ply_xyz(path), path=path)
        else:
            self.win.replace_cloud(prepared.points, path=path, display=prepared.display,
                                   display_key=prepared.display_key, grid=prepared.grid)
        self.win.cloud_label.setText(Path(path).name)
        self.win.cloud_label.setToolTip(path)
        backend = resolve_display_backend(
            self.win.settings.view.display_downsample_backend
        )
        self.win.after_view_sync(self.win.plotter.reset_camera)
        self.win.uv_panel.show_uv_for_selection()

        def loaded() -> None:
            self.win.status(
                f"loaded {len(self.win.full_points):,} points "
                f"(displaying {self.win.display_point_count:,} via {backend})"
            )
            self.win.refresh_source_metadata()
            if prepared is not None and prepared.grid is not None:
                self.win.status("spatial index ready (cached)")

        self.win.after_view_sync(loaded)
        self.win.sync_action_states()
        # the pick index is built on the first P (switching scans is mostly for viewing)
        if ensure_grid:
            self.ensure_grid()

    def source_cloud_path(self) -> str:
        return str(
            self.win.cloud_path or self.win.cloud_edit_path or ""
        ).strip()

    def finish_background(self) -> None:
        """Drop wanted index builds and wait for a running one (window closing)."""
        self.cancel_grid_build()
        thread = self._grid_thread
        if thread is not None:
            thread.wait()

    def cancel_grid_build(self) -> None:
        """Stop wanting a spatial index (the cloud is going away).

        A running build cannot be stopped: it finishes, its result is dropped,
        and no other build starts before it ends.
        """
        pending = self._grid_jobs.wanted
        self._grid_jobs.cancel()
        if pending is not None and pending != self._grid_jobs.running:
            self._grid_results.pop(pending).cancel()

    def _grid_job(self) -> _GridJob:
        cell = VoxelHashGrid.cell_size_for_radius(self.win.settings.detection.local_radius_mm)
        return _GridJob(self.win.full_points, cell, self.source_cloud_path(), self.win.scans_panel.scan_cache_dir())

    def _grid_ready(self, job: _GridJob) -> bool:
        return self.win.grid is not None and self.win.grid.cell_size == job.cell

    def _grid_from_cache(self, job: _GridJob) -> bool:
        if self.on_grid_cache_read is not None:
            self.on_grid_cache_read()
        source = self.source_cloud_path()
        if not source:
            return False
        cached = load_voxel_grid(self.win.scans_panel.scan_cache_dir(), job.points, source, job.cell)
        if cached is None:
            return False
        self.win.attach_to_cloud(job.points, grid=cached)
        self.win.status("spatial index ready (cached)")
        return True

    def schedule_grid_build(self) -> None:
        """Start a background spatial index after a cloud is opened (multi-scan)."""
        if len(self.win.full_points) == 0:
            return
        job = self._grid_job()
        if self._grid_ready(job):
            return
        if self.view.operations is None and self._grid_from_cache(job):
            return
        if self.view.operations is not None and self.on_grid_cache_read is not None:
            self.on_grid_cache_read()
        self.win.status(
            f"building spatial index in background "
            f"({len(job.points):,} pts, cell={job.cell:.1f} mm) ..."
        )
        self._request_grid(job)

    def _request_grid(self, job) -> Future:
        pending = self._grid_jobs.wanted
        if pending is not None and pending != job and pending != self._grid_jobs.running:
            self._grid_results.pop(pending).cancel()
        outcome = self._grid_results.setdefault(job, Future())
        self._grid_jobs.request(job)
        return outcome

    def _start_grid_thread(self, job: _GridJob) -> None:
        worker = _GridWorker(job, background_cache=self.view.operations is not None, parent=self.win)
        worker.built.connect(self._on_grid_built, Qt.QueuedConnection)
        worker.finished.connect(worker.deleteLater)
        self._grid_thread = worker
        worker.start()

    @Slot(object, object, bool, object)
    def _on_grid_built(self, job: _GridJob, grid, cached: bool, error: Exception | None) -> None:
        self._grid_thread = None
        outcome = self._grid_results.pop(job)
        if not self._grid_jobs.done(job) or self.win.closed:
            outcome.cancel()
            return
        if error is not None:
            self._grid_error = f"{type(error).__name__}: {error}"
            self.win.status(f"spatial index failed: {self._grid_error}")
            outcome.set_exception(UserError(f"spatial index failed: {error}"))
            return
        if job != self._grid_job() or not self.win.attach_to_cloud(job.points, grid=grid):
            outcome.cancel()
            return  # built for a cloud that is no longer open
        if self.view.operations is None and not cached:
            _save_index(job, grid)
        self.win.status("spatial index ready (cached)" if cached else "spatial index ready")
        outcome.set_result(grid)

    def grid_steps(self):
        """Read the current index or await the build requested for this scan."""
        job = self._grid_job()
        if self._grid_ready(job):
            return self.win.grid
        if self.view.operations is None:
            return self.ensure_grid()
        if self.on_grid_cache_read is not None and job not in self._grid_results:
            self.on_grid_cache_read()
        outcome = self._request_grid(job)
        self.win.status(
            f"building spatial index ({len(job.points):,} pts, cell={job.cell:.1f} mm) — please wait ..."
        )
        return (yield outcome)

    def ensure_grid(self) -> VoxelHashGrid:
        """The spatial index of the open cloud, waiting for (or starting) its build."""
        if len(self.win.full_points) == 0:
            raise UserError("no cloud loaded")
        job = self._grid_job()
        if self._grid_ready(job) or self._grid_from_cache(job):
            return self.win.grid
        self._grid_error = ""
        self._request_grid(job)
        self.win.status(
            f"building spatial index ({len(job.points):,} pts, "
            f"cell={job.cell:.1f} mm) — please wait ..."
        )
        while not self._grid_ready(job) and self._grid_jobs.running is not None:
            self.win.pump()  # the comparison dispatcher delivers the result here
            thread = self._grid_thread
            if thread is not None:
                thread.wait(50)
        if not self._grid_ready(job):
            raise RuntimeError(f"spatial index failed: {self._grid_error or 'cancelled'}")
        return self.win.grid

    # ------------------------------------------------------------------
    # rendering
    # ------------------------------------------------------------------

    def prepare_display_points(self) -> np.ndarray:
        if self.win.base_display_xyz is not None:
            return self.win.base_display_xyz
        v = self.win.settings.view
        voxel = float(v.display_voxel_size_mm)
        max_points = int(v.display_max_points)
        backend = v.display_downsample_backend
        source = self.source_cloud_path()
        cache_dir = self.win.scans_panel.scan_cache_dir()
        if source:
            cached = load_display_xyz(
                cache_dir,
                len(self.win.full_points),
                source,
                voxel_size=voxel,
                max_points=max_points,
                backend=backend,
            )
            if cached is not None:
                self.win.attach_to_cloud(self.win.full_points, display=cached, display_key=display_key(v))
                self.win.status("display ready (cached)")
                return self.win.base_display_xyz
        resolved = resolve_display_backend(backend)
        self.win.status(
            f"decimating {len(self.win.full_points):,} points for display "
            f"({resolved}) ..."
        )
        self.win.pump()
        xyz = display_xyz(
            self.win.full_points,
            voxel,
            max_points,
            backend=backend,
        )
        self.win.attach_to_cloud(self.win.full_points, display=xyz, display_key=display_key(v))
        if source:
            save_display_xyz(
                cache_dir,
                xyz,
                source,
                len(self.win.full_points),
                voxel_size=voxel,
                max_points=max_points,
                backend=backend,
            )
        return self.win.base_display_xyz
