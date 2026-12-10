"""Manage the active Mark scan, its clouds and sticker observations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


from cloudet.core.plyio import read_ply_count, read_ply_xyz
from cloudet.mark.group_model import DiskGroupRepository
from cloudet.data.cloud_memory_cache import CloudRamCache, cloud_cache_key
from cloudet.data.store import SourceInfo
from cloudet.data.layout import scan_dir
from cloudet.data.scan_projects import is_multiscan, is_new_project
from cloudet.data.scans import ScanSet, load_scans, resolve_cloud_path
from cloudet.data.spatial_cache import display_key
from cloudet.gui.mark.cloud_access import read_cloud_for_browser
from cloudet.mark.sticker_export import pending_export_message

from .scan_import import ScanImport
from .scan_markers import ScanMarkers
from .sticker_panel import StickerPanel



class MarkScans(ScanImport, ScanMarkers, StickerPanel):
    """Open scans and retain their edit state and view across switches."""

    _ms_cloud_ram: Any = None

    def __init__(self, win):
        self.win = win
        self._ms_overlay_actors = []
        self._ms_marker_set = None
        self._ms_marker_error = None
        self.ms_import_act = None
        self._scan_cameras = {}
        self._default_view_angle = None
        self.export_pending = False
        self._prepared_export = None
        win.signals.listen(win.signals.registration_changed, self.ms_on_transforms_changed)
        win.signals.listen(win.signals.edit_state_changed, self._ms_on_edit_state_changed)

    # At most one decoded cloud besides the open scan (point-budget capped).
    _MS_CLOUD_CACHE_MAX = 1

    def ms_setup(self, path: Path) -> None:
        """Open the project at ``path`` (a folder with scans.json, or a new one: every project is a
        multi-scan project; one scan is one that skips Mark and Register).

        Starts a fresh edit model for the project and opens a scan (index only).
        """
        self.export_pending = bool(pending_export_message(path))
        self._ms_marker_set = None
        self._ms_marker_error = None
        self._ms_cloud_ram = CloudRamCache(
            max_entries=int(self._MS_CLOUD_CACHE_MAX),
            max_points=self._ms_cloud_cache_budget(),
        )
        detection = lambda: self.win.settings.detection  # noqa: E731
        old_single = not (is_multiscan(path) or is_new_project(path))  # an older single-scan project: not read
        self.win.old_single_project = old_single
        self.win.project_root = Path(path)
        self.win.scans = load_scans(path) or ScanSet()
        repo = DiskGroupRepository(
            root=self.win.project_root,
            points_for=self._ms_points_for,
            source_for=self._ms_source_for,
            detection_for=detection,
        )
        self.win.initialize_edit_state(repo)
        self._ms_sync_actions()
        self.win.workspace_panel.ws_fill_browser()
        for name in ("open_cloud_btn", "load_cloud_btn"):
            if hasattr(self, name):
                getattr(self, name).setEnabled(False)
        if self.win.source_card is not None:
            self.win.source_card.setVisible(False)
        self._ms_draw_overlays()
        n = len(self.project_scan_ids())
        if n:
            self._ms_open_first_scan(n)
        elif old_single:
            self.win.status("an older single-scan project: its groups are not read; add its cloud under "
                            "Add scans in Mark (Import copies its groups into a scan)")
        else:
            self.win.status("new project: add point clouds in Mark with Add scans (the top of its Browser)")
        self.refresh_marker_rows(reload_disk=True)
        self.win.reload_registration()
        self.win.signals.notify(self.win.signals.project_changed)

    def _ms_open_first_scan(self, n: int) -> None:
        """Open the project's first fixed scan (else its first) with its cloud, so the scan shown
        as open is. Its cloud missing (a disk not mounted) or unreadable: its groups and markers
        only, and the status says why (Open loads the cloud later)."""
        fixed = [s.id for s in self.win.scans.enabled() if s.fixed]
        sid = fixed[0] if fixed else self.project_scan_ids()[0]
        scan = next(s for s in self.win.scans.scans if s.id == sid)
        cloud = resolve_cloud_path(self.win.project_root, scan)
        why = None
        if cloud.is_file():
            try:
                self._ms_switch(sid, load_cloud=True)
            except Exception as e:  # unreadable PLY: the project still opens
                why = f"could not read its cloud ({e})"
        else:
            why = f"its cloud is not found ({cloud})"
        if why is not None:
            self._ms_switch(sid, load_cloud=False)
            self.win.status(f"multi-scan project: {n} scans; {sid}: groups only, {why}")
            return
        self.win.status(f"multi-scan project: {n} scans; {sid} open "
                         f"({len(self.win.full_points):,} points)")

    def _ms_points_for(self, sid: str) -> np.ndarray:
        """Source cloud of ``sid`` for saving its groups (open scan, RAM cache, else the PLY)."""
        if sid == self.win.open_scan and len(self.win.full_points):
            return self.win.full_points
        cloud = resolve_cloud_path(self.win.project_root, self.win.scans.get(sid))
        slot = self._ms_cloud_ram.peek(sid, key=cloud_cache_key(cloud))
        if slot is not None:
            return slot["points"]
        # runs inside ProjectModel.save: show progress without running the event loop
        self.win.status_now(f"{sid}: reading {cloud.name} to save its groups ...")
        return read_ply_xyz(cloud)

    def _ms_source_for(self, sid: str) -> SourceInfo:
        cloud = resolve_cloud_path(self.win.project_root, self.win.scans.get(sid))
        return SourceInfo(
            path=str(cloud),
            n_points=int(read_ply_count(cloud)),
            size_bytes=cloud.stat().st_size if cloud.is_file() else None,
        )

    def project_scan_ids(self) -> list[str]:
        """Ids of the project's enabled scans, in scans.json order ([] outside a multi-scan project)."""
        return [s.id for s in self.win.scans.enabled()] if self.win.scans is not None else []

    def scan_cache_dir(self) -> Path:
        """Folder whose ``cache/`` display and pick indexes use (always Register's)."""
        if self.win.open_scan is not None:
            return scan_dir(self.win.project_root, self.win.open_scan)
        return self.win.project_dir

    def _ms_dirty_sids(self) -> list[str]:
        """Scan ids in the current phase with groups that differ from disk."""
        if self.win.model is None:
            return []
        return self.win.model.dirty_sids()

    def ms_dirty(self) -> bool:
        return bool(self._ms_dirty_sids())

    def _ms_discard_dirty(self) -> None:
        """Drop the edits of every dirty scan in the phase (the open scan reloads)."""
        self.win.model.discard_all()

    def _ms_cloud_cache_budget(self) -> int:
        if self.win.settings is not None and getattr(self.win.settings, "view", None) is not None:
            return int(getattr(self.win.settings.view, "cloud_cache_max_points", 20_000_000))
        return 20_000_000

    def _ms_cloud_cache_put(self, sid: str | None) -> None:
        """Remember the open cloud so switching back skips the PLY read."""
        if sid is None or len(self.win.full_points) == 0:
            return
        path = str(
            self.win.cloud_path
            or self.win.cloud_edit_path
            or ""
        )
        key = cloud_cache_key(path)
        if key is None:
            return
        ram = self._ms_cloud_ram
        if ram is None:
            self._ms_cloud_ram = CloudRamCache(
                max_entries=int(self._MS_CLOUD_CACHE_MAX),
                max_points=self._ms_cloud_cache_budget(),
            )
            ram = self._ms_cloud_ram
        ram.max_entries = int(self._MS_CLOUD_CACHE_MAX)
        ram.max_points = self._ms_cloud_cache_budget()
        ram.put(
            sid,
            {
                "points": self.win.full_points,
                "display": self.win.base_display_xyz,
                "display_key": display_key(self.win.settings.view),
                "grid": self.win.grid,
                "path": path,
                "n_points": len(self.win.full_points),
            },
            key=key,
        )

    def _ms_cloud_cache_take(self, sid: str, cloud: Path | None = None) -> dict | None:
        ram = self._ms_cloud_ram
        if ram is None:
            return None
        key = cloud_cache_key(cloud) if cloud is not None else None
        return ram.take(sid, key=key)

    def _ms_apply_cloud_slot(self, slot: dict, cloud: Path) -> None:
        """Restore a cached cloud into the viewer (no PLY read)."""
        self.win.replace_cloud(
            slot["points"],
            path=slot.get("path") or str(cloud),
            display=slot.get("display"),
            display_key=slot.get("display_key") if slot.get("display") is not None else None,
            grid=slot.get("grid"),
        )
        self.win.set_cloud_source(str(cloud))
        self.win.uv_panel.show_uv_for_selection()
        self.win.after_view_sync(self.win.refresh_source_metadata)  # counts what is drawn
        self.win.sync_action_states()
        n = len(self.win.full_points)
        cached = " + index" if self.win.grid is not None else ""
        self.win.status(f"restored {n:,} points from memory{cached}")

    def ms_choose(self, sid: str | None) -> None:
        """Open scan ``sid`` and load its point cloud (other scans keep their edits)."""
        if sid is None:
            return
        # Same scan with no cloud yet: Open loads the PLY without re-asking.
        if sid == self.win.open_scan and len(self.win.full_points):
            return
        self._ms_switch(sid, load_cloud=True)

    def choose_browser_scan(self, sid):
        self._open_scan(sid)

    def _open_scan(self, scan_id, on_open=None):
        if scan_id == self.win.open_scan and len(self.win.full_points):
            if on_open is not None:
                on_open()
            return
        source = self.scan_cloud_path(scan_id)
        if not source.is_file() or self.has_cached_cloud(scan_id, source):
            self.ms_choose(scan_id)
            if on_open is not None:
                on_open()
            return
        self.win.run_mark_operation(self._open_scan_steps(scan_id, source, on_open))

    def _open_scan_steps(self, scan_id, source, on_open):
        host = self.win
        host.status(f"Opening {scan_id} …")
        cache = scan_dir(host.project_root, scan_id)
        configuration = display_key(host.settings.view)
        radius = host.settings.detection.local_radius_mm
        try:
            prepared = yield lambda: read_cloud_for_browser(source, cache, configuration, radius)
        except (OSError, ValueError) as error:
            prepared = error
        self.open_prepared_scan(scan_id, prepared)
        if on_open is not None:
            on_open()

    def scan_cloud_path(self, sid: str) -> Path:
        """Resolve the source point cloud of one project scan."""
        scan = next(scan for scan in self.win.scans.scans if scan.id == sid)
        return resolve_cloud_path(self.win.project_root, scan)

    def has_cached_cloud(self, sid: str, cloud: Path) -> bool:
        """Whether the requested cloud can be restored from RAM."""
        ram = self._ms_cloud_ram
        return ram is not None and ram.peek(sid, key=cloud_cache_key(cloud)) is not None

    def open_prepared_scan(self, sid: str, prepared) -> None:
        """Open a scan using the result of prepared cloud loading."""
        self._ms_switch(sid, prepared=prepared)

    def _ms_switch(self, sid: str, *, load_cloud: bool = True, prepared=None) -> None:
        """Make ``sid`` the open scan; optionally read its PLY.

        Edit state is the model's: opening a scan only changes which scan is
        shown. What happens here is resource handling (clouds, caches, the pick
        index) and per-scan view state. The 3D view is rendered once, at the end.
        """
        with self.win.rendering_held(), self.win.batch_view_updates():  # the old scan stays shown until then
            if prepared is None:
                self._ms_switch_now(sid, load_cloud=load_cloud)
            else:
                self._ms_switch_now(sid, load_cloud=load_cloud, prepared=prepared)

    def _ms_switch_now(self, sid: str, *, load_cloud: bool, prepared=None) -> None:
        host = self.win
        host.status_now(f"Opening {sid} …")
        previous = host.open_scan
        if previous is not None and previous != sid:
            camera = self._ms_camera()
            if camera is not None:
                vtk_camera = host.plotter.camera
                self._scan_cameras[previous] = (camera, vtk_camera.GetViewAngle(), vtk_camera.GetParallelScale())
        cloud = self.scan_cloud_path(sid)
        if load_cloud and not cloud.is_file():
            raise FileNotFoundError(f"{sid}: cloud not found: {cloud}")
        prev = self.win.open_scan
        keep_cloud = load_cloud and sid == prev and len(self.win.full_points) > 0
        cached = None
        if load_cloud and not keep_cloud:
            # Take the target before caching the current scan so a 1-slot cache
            # does not evict the cloud we are about to restore.
            cached = self._ms_cloud_cache_take(sid, cloud)
            if prev is not None and prev != sid and len(self.win.full_points):
                self._ms_cloud_cache_put(prev)
        if not keep_cloud:
            self.win.groups_panel.cancel_grid_build()
            self.win.replace_cloud(None)
        self.win.groups_panel.reset_scan_view()
        d = scan_dir(self.win.project_root, sid)
        d.mkdir(parents=True, exist_ok=True)
        self.win.set_work_dir(d)
        self.win.set_cloud_source(str(cloud))
        self.win.model.open_scan(sid)
        if keep_cloud:
            pass  # the same cloud: the groups follow the model's notification
        elif load_cloud:
            if cached is not None:
                self._ms_apply_cloud_slot(cached, cloud)
            elif prepared is None:
                # Defer pick-index build until first P — switching is for viewing
                # groups/markers most of the time.
                self.win.groups_panel.load_cloud()
            else:
                self.win.groups_panel.load_cloud(prepared=prepared)
        else:
            self.win.set_cloud_source(str(cloud), note=" (not loaded)")
            self.win.refresh_source_metadata()  # the base goes with the cloud (the batch's sync)
        self.win.after_view_sync(self.win.groups_panel.update_project_labels)  # counts what is drawn
        self.win.after_view_sync(self._restore_camera)  # after load_cloud's reset
        self.refresh_marker_rows(reload_disk=False)
        if load_cloud:
            self.win.status(
                f"{sid} (register): {len(self.win.full_points):,} points, {len(self.win.groups)} groups"
            )
            # Build the pick index in the background when missing (RAM restore
            # may already include a grid).
            if (
                self.win.grid is None
                and len(self.win.full_points)
            ):
                self.win.after_view_sync(self.win.groups_panel.schedule_grid_build)
        else:
            self.win.status(
                f"{sid} (register): {len(self.win.groups)} groups (index only; "
                f"Open to load {cloud.name})"
            )
        self.win.signals.notify(self.win.signals.open_scan_changed)

    def _ms_camera(self):
        if self.win.view_frame is not None or not len(self.win.full_points):
            return None
        try:
            return self.win.plotter.camera_position
        except Exception:
            return None

    def _restore_camera(self):
        host = self.win
        if not len(host.full_points):
            return
        plotter = host.plotter
        vtk_camera = plotter.camera
        if self._default_view_angle is None:
            self._default_view_angle = vtk_camera.GetViewAngle()
        saved = self._scan_cameras.get(host.open_scan)
        if saved is not None:
            position, angle, scale = saved
            vtk_camera.SetViewAngle(angle)
            vtk_camera.SetParallelScale(scale)
            plotter.camera_position = position
            plotter.render()
        elif (base := plotter.actors.get("base")) is not None:
            vtk_camera.SetViewAngle(self._default_view_angle)
            plotter.camera_position = plotter.get_default_cam_pos()
            plotter.renderer.reset_camera(bounds=base.GetBounds())

    def ms_project_label(self) -> str | None:
        return f"{self.win.project_root.name} / {self.win.open_scan or '(no scan)'}{self.win.workspace_panel.title_suffix()}"
