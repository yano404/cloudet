"""Manage the active Mark scan, its clouds and sticker observations."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cloudet.core.plyio import read_ply_count
from cloudet.mark.plane_model import DiskPlaneRepository
from cloudet.data.cloud_identity import CloudSource, capture_cloud_source
from cloudet.data.cloud_memory_cache import CloudRamCache, cloud_cache_key
from cloudet.data.manifest import SourceInfo
from cloudet.data.layout import scan_dir
from cloudet.data.scan_projects import is_multiscan, is_new_project
from cloudet.data.scans import resolve_cloud_path
from cloudet.data.spatial_cache import display_key
from cloudet.gui.common.viewport import ActorCameraFit
from cloudet.gui.mark.cloud_access import read_cloud_for_browser

class MarkScans:
    """Open scans and retain their edit state and view across switches."""

    def __init__(self, page):
        self.page = page
        self._cloud_cache = None
        self._scan_cameras = {}
        self._default_view_angle = None

    # At most one decoded cloud besides the open scan (point-budget capped).
    CLOUD_CACHE_ENTRIES = 1

    def start_project(self, path: Path) -> None:
        """Open the project at ``path`` (a folder with scans.json, or a new one: every project is a
        multi-scan project; one scan is one that skips Mark and Register).

        Starts a fresh edit model for the project and opens a scan (index only).
        """
        self._cloud_cache = CloudRamCache(
            max_entries=self.CLOUD_CACHE_ENTRIES,
            max_points=self._cloud_cache_budget(),
        )
        detection = lambda: self.page.state.settings.detection  # noqa: E731
        old_single = not (is_multiscan(path) or is_new_project(path))  # an older single-scan project: not read
        self.page.state.old_single_project = old_single
        repository = DiskPlaneRepository(
            root=self.page.window().project_state.view.root,
            points_for=self._points_for_save,
            source_for=self._source_for_save,
            detection_for=detection,
        )
        self.page.edits.open(repository)
        self.page.browser.plane_tree.refresh_tree()
        scan_count = len(self.project_scan_ids())
        if scan_count:
            self._open_first_scan(scan_count)
        elif old_single:
            self.page.window().status("single-scan project: add its cloud under "
                            "Add scans in Mark", workspace="mark")
        else:
            self.page.window().status("new project: add point clouds in Mark with Add scans (the top of its Browser)", workspace="mark")
        self.page.stickers.refresh_marker_rows()

    def _open_first_scan(self, scan_count: int) -> None:
        """Open the project's first fixed scan (else its first) with its cloud, so the scan shown
        as open is. Its cloud missing (a disk not mounted) or unreadable: its planes and markers
        only, and the status says why (Open loads the cloud later)."""
        fixed = [scan.id for scan in self.page.window().project_state.view.scans.enabled() if scan.fixed]
        scan_id = fixed[0] if fixed else self.project_scan_ids()[0]
        scan = next(scan for scan in self.page.window().project_state.view.scans.scans if scan.id == scan_id)
        cloud = resolve_cloud_path(self.page.window().project_state.view.root, scan)
        cloud_problem = None
        if cloud.is_file():
            try:
                self.switch_scan(scan_id, load_cloud=True)
            except Exception as error:  # unreadable PLY: the project still opens
                cloud_problem = f"could not read its cloud ({error})"
        else:
            cloud_problem = f"its cloud is not found ({cloud})"
        if cloud_problem is not None:
            self.switch_scan(scan_id, load_cloud=False)
            self.page.window().status(
                f"multi-scan project: {scan_count} scans; {scan_id}: planes only, {cloud_problem}", workspace="mark"
            )
            return
        self.page.window().status(f"multi-scan project: {scan_count} scans; {scan_id} open "
                         f"({len(self.page.state.full_points):,} points)", workspace="mark")

    def _point_source_for_save(self, scan_id: str) -> CloudSource:
        selected = capture_cloud_source(self.scan_cloud_path(scan_id))
        document = self.page.window().project_state.mark.doc(scan_id)
        if document is not None and document.point_source is not None and selected != document.point_source:
            raise OSError(f"{scan_id}: the scan points changed after they were opened. Unsaved planes were kept.")
        selected.require_same_cloud()
        return selected

    def _points_for_save(self, scan_id: str) -> np.ndarray:
        """Read only the point-file version associated with the scan's plane indices."""
        source = self._point_source_for_save(scan_id)
        state = self.page.state
        if scan_id == state.open_scan and len(state.full_points):
            return state.full_points
        key = cloud_cache_key(source)
        cached_cloud = None if self._cloud_cache is None or key is None else self._cloud_cache.peek(scan_id, key=key)
        if cached_cloud is not None:
            return cached_cloud["points"]
        self.page.window().status_now(f"{scan_id}: reading {source.selected.name} to save its planes ...", workspace="mark")
        return source.read_points()

    def _source_for_save(self, scan_id: str) -> SourceInfo:
        source = self._point_source_for_save(scan_id)
        count = read_ply_count(source.path)
        source.require_same_cloud()
        return SourceInfo(path=str(source.selected), n_points=count, size_bytes=source.version.size_bytes)

    def project_scan_ids(self) -> list[str]:
        """Ids of the project's enabled scans, in scans.json order ([] outside a multi-scan project)."""
        catalogue = self.page.window().project_state.view.scans
        return [scan.id for scan in catalogue.enabled()] if catalogue is not None else []

    def scan_cache_dir(self) -> Path:
        """Folder whose ``cache/`` display and pick indexes use (always Register's)."""
        if self.page.state.open_scan is not None:
            return scan_dir(self.page.window().project_state.view.root, self.page.state.open_scan)
        return self.page.state.project_dir

    def dirty_scan_ids(self) -> list[str]:
        """Scan IDs with planes that differ from disk."""
        if self.page.window().project_state.mark is None:
            return []
        return self.page.window().project_state.mark.dirty_sids()

    def has_dirty_planes(self) -> bool:
        """Report whether any loaded scan has unsaved plane edits."""
        return bool(self.dirty_scan_ids())

    def _cloud_cache_budget(self) -> int:
        return int(self.page.state.view_settings.cloud_cache_max_points)

    def refresh_cache_budget(self):
        """Apply the new memory budget before the next scan switch."""
        if self._cloud_cache is not None:
            self._cloud_cache.set_point_budget(self._cloud_cache_budget())

    def release_clouds(self):
        """Release the open scan and the cached cloud once their jobs have stopped."""
        self._cloud_cache = None
        self.page.state.replace_cloud()

    def _remember_open_cloud(self, scan_id: str | None) -> None:
        """Remember the open cloud so switching back skips the PLY read."""
        if scan_id is None or len(self.page.state.full_points) == 0:
            return
        source = self.page.state.cloud_source
        if source is None or not source.matches_point_file():
            return
        key = cloud_cache_key(source)
        if key is None:
            return
        cache = self._cloud_cache
        if cache is None:
            self._cloud_cache = CloudRamCache(
                max_entries=int(self.CLOUD_CACHE_ENTRIES),
                max_points=self._cloud_cache_budget(),
            )
            cache = self._cloud_cache
        cache.max_entries = int(self.CLOUD_CACHE_ENTRIES)
        cache.max_points = self._cloud_cache_budget()
        cache.put(
            scan_id,
            {
                "points": self.page.state.full_points,
                "display": self.page.state.base_display_xyz,
                "display_key": display_key(self.page.state.view_settings),
                "grid": self.page.state.grid,
                "source": source,
                "n_points": len(self.page.state.full_points),
            },
            key=key,
        )

    def _take_cached_cloud(self, scan_id: str, cloud: Path) -> dict | None:
        cache = self._cloud_cache
        if cache is None:
            return None
        key = cloud_cache_key(cloud)
        return None if key is None else cache.take(scan_id, key=key)

    def _restore_cached_cloud(self, cached_cloud: dict, cloud: Path) -> None:
        """Restore a cached cloud into the viewer (no PLY read)."""
        source = cached_cloud["source"]
        source.require_same_cloud()
        self.page.state.replace_cloud(
            cached_cloud["points"],
            path=str(cloud), source=source,
            display=cached_cloud.get("display"),
            display_key=cached_cloud.get("display_key") if cached_cloud.get("display") is not None else None,
            grid=cached_cloud.get("grid"),
        )
        self.page.state.set_cloud_source(str(cloud))
        self.page.face.show_uv_for_selection()
        self.page.browser.sync_action_states()
        point_count = len(self.page.state.full_points)
        index_note = " + index" if self.page.state.grid is not None else ""
        self.page.window().status(f"restored {point_count:,} points from memory{index_note}", workspace="mark")

    def _reusable_open_cloud(self, scan_id):
        state = self.page.state
        return (scan_id == state.open_scan and len(state.full_points) > 0
                and (state.cloud_source is None or state.cloud_source.matches_point_file()))

    def open_cloud_now(self, sid: str | None) -> None:
        """Open scan ``sid`` and load its point cloud (other scans keep their edits)."""
        if sid is None:
            return
        # Same scan with no cloud yet: Open loads the PLY without re-asking.
        if self._reusable_open_cloud(sid):
            return
        self.switch_scan(sid, load_cloud=True)

    def open_scan(self, scan_id, on_open=None):
        """Open a scan for the user, reading an uncached cloud off thread."""
        if self._reusable_open_cloud(scan_id):
            if on_open is not None:
                on_open()
            return
        source = self.scan_cloud_path(scan_id)
        if not source.is_file() or self.has_cached_cloud(scan_id, source):
            self.open_cloud_now(scan_id)
            if on_open is not None:
                on_open()
            return
        self.page.run_mark_operation(self._open_scan_steps(scan_id, source, on_open))

    def _open_scan_steps(self, scan_id, source, on_open):
        page = self.page
        page.window().status(f"Opening {scan_id} …", workspace="mark")
        cache = scan_dir(page.window().project_state.view.root, scan_id)
        configuration = display_key(page.state.view_settings)
        radius = page.state.settings.detection.local_radius_mm
        try:
            prepared = yield lambda: read_cloud_for_browser(source, cache, configuration, radius)
        except (OSError, ValueError) as error:
            prepared = error
        self.open_prepared_scan(scan_id, prepared)
        if on_open is not None:
            on_open()

    def scan_cloud_path(self, sid: str) -> Path:
        """Resolve the source point cloud of one project scan."""
        scan = next(scan for scan in self.page.window().project_state.view.scans.scans if scan.id == sid)
        return resolve_cloud_path(self.page.window().project_state.view.root, scan)

    def has_cached_cloud(self, sid: str, cloud: Path) -> bool:
        """Whether the requested cloud can be restored from RAM."""
        cache = self._cloud_cache
        key = cloud_cache_key(cloud)
        return cache is not None and key is not None and cache.peek(sid, key=key) is not None

    def open_prepared_scan(self, sid: str, prepared) -> None:
        """Open a scan using the result of prepared cloud loading."""
        self.switch_scan(sid, prepared=prepared)

    def switch_scan(self, sid: str, *, load_cloud: bool = True, prepared=None) -> None:
        """Make ``sid`` the open scan; optionally read its PLY.

        Edit state is the model's: opening a scan only changes which scan is
        shown. What happens here is resource handling (clouds, caches, the pick
        index) and per-scan view state. The 3D view is rendered once, at the end.
        """
        camera = None

        def publish():
            self.page.publish_view(camera)

        with self.page.state.batch_view_updates(publish=publish):
            self._switch_now(sid, load_cloud=load_cloud, prepared=prepared)
            camera = self._camera_for_open_scan()
        if load_cloud and self.page.state.grid is None and len(self.page.state.full_points):
            self.page.browser.cloud.schedule_grid_build()

    def _switch_now(self, sid: str, *, load_cloud: bool, prepared=None) -> None:
        page = self.page
        page.window().status_now(f"Opening {sid} …", workspace="mark")
        previous = page.state.open_scan
        if previous is not None and previous != sid and len(page.state.full_points):
            camera = page.window().view3d.camera_state()
            if camera is not None:
                self._scan_cameras[previous] = camera
        cloud = self.scan_cloud_path(sid)
        if load_cloud and not cloud.is_file():
            raise FileNotFoundError(f"{sid}: cloud not found: {cloud}")
        model = page.window().project_state.mark
        if load_cloud and (model.is_dirty(sid) or model.planes(sid)):
            model.check_point_source(sid)
        current_scan = self.page.state.open_scan
        keep_cloud = load_cloud and self._reusable_open_cloud(sid)
        cached_cloud = None
        if load_cloud and not keep_cloud:
            # Take the target before caching the current scan so a 1-slot cache
            # does not evict the cloud we are about to restore.
            cached_cloud = self._take_cached_cloud(sid, cloud)
            if current_scan is not None and current_scan != sid and len(self.page.state.full_points):
                self._remember_open_cloud(current_scan)
        if not keep_cloud:
            self.page.browser.cloud.cancel_grid_build()
            self.page.state.replace_cloud(None)
        self.page.browser.reset_scan_view()
        if current_scan != sid:
            page.reset_point_sizes()
        work_directory = scan_dir(self.page.window().project_state.view.root, sid)
        work_directory.mkdir(parents=True, exist_ok=True)
        self.page.state.set_work_dir(work_directory)
        self.page.state.set_cloud_source(str(cloud))
        self.page.window().project_state.open_mark_scan(sid)
        if keep_cloud:
            pass  # the same cloud: the planes follow the model's notification
        elif load_cloud:
            if cached_cloud is not None:
                self._restore_cached_cloud(cached_cloud, cloud)
            elif prepared is None:
                # Defer pick-index build until first P — switching is for viewing
                # planes/markers most of the time.
                self.page.browser.cloud.load_cloud()
            else:
                self.page.browser.cloud.load_cloud(prepared=prepared)
        self.page.stickers.refresh_marker_rows()
        if load_cloud:
            self.page.window().status(
                f"{sid} (register): {len(self.page.state.full_points):,} points, {len(self.page.edits.planes)} planes", workspace="mark"
            )
        else:
            self.page.window().status(
                f"{sid} (register): {len(self.page.edits.planes)} planes (index only; "
                f"Open to load {cloud.name})", workspace="mark"
            )

    def _camera_for_open_scan(self):
        page = self.page
        view = page.window().view3d
        camera = view.camera_state()
        if not len(page.state.full_points) or camera is None:
            return
        if self._default_view_angle is None:
            self._default_view_angle = camera.angle
        saved = self._scan_cameras.get(page.state.open_scan)
        return saved if saved is not None else ActorCameraFit("base", self._default_view_angle)
