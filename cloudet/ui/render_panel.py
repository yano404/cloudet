"""3D view actor rendering (base cloud, groups, plane bbox, frame overlay)."""

from __future__ import annotations
import weakref
from types import MappingProxyType

import numpy as np
import pyvista as pv
from PySide6.QtCore import Signal

from cloudet.core.neighbors import display_xyz
from cloudet.core.plane import Plane
from cloudet.project.schema import plane_from_json
from cloudet.ui.errors import report_exception
from cloudet.ui.one_at_a_time import OneAtATime
from cloudet.ui.workers import Worker
from cloudet.ui.widgets import _line_tube_mesh
from cloudet.ui.view_coords import to_view_points

# Groups up to this many points are decimated on the UI thread (~15 ms);
# larger ones in the background, so a switch or a pick never waits for them.
SYNC_GROUP_DISPLAY_POINTS = 250_000


class _GroupDisplayJob:
    """Display points wanted for some groups of one cloud (compared by identity)."""

    __slots__ = ("points", "items", "settings")

    def __init__(self, points, items, settings):
        self.points = points
        self.items = tuple(items)  # (gid, indices)
        self.settings = settings

    def __eq__(self, other):
        return (
            isinstance(other, _GroupDisplayJob)
            and other.points is self.points
            and other.settings == self.settings
            and len(other.items) == len(self.items)
            and all(a[0] == b[0] and a[1] is b[1] for a, b in zip(other.items, self.items))
        )

    def __hash__(self):
        return hash((id(self.points), self.settings, tuple(g for g, _ in self.items)))


def _group_display_xyz(points, indices, settings) -> np.ndarray:
    voxel, max_points, backend = settings
    return display_xyz(points[indices], voxel, max_points, backend=backend)


class _GroupDisplayWorker(Worker):
    """Decimate group points for display off the UI thread; always reports once."""

    built = Signal(object, object)  # job, {gid: xyz or error text}

    def __init__(self, job: _GroupDisplayJob, parent=None):
        super().__init__(parent)
        self.job = job

    def stop(self) -> None:
        """Decimation cannot be stopped; its result is dropped."""

    def run(self) -> None:
        out = {}
        for gid, idx in self.job.items:  # one group's failure does not fail the others
            try:
                out[gid] = _group_display_xyz(self.job.points, idx, self.job.settings)
            except Exception as e:  # reported on the UI thread
                report_exception(e, f"display points of group {gid}")
                out[gid] = f"{type(e).__name__}: {e}"
        self.built.emit(self.job, out)


class RenderPanel:
    """PyVista actor refresh for base cloud, groups, and active plane bbox."""

    _group_actor_state: MappingProxyType = MappingProxyType({})

    def __init__(self, win):
        self.win = win  # the main window: shared state and services
        # Display points per group: (id(cloud), gid) -> (weakref to cloud, indices,
        # settings, xyz, or the error text if decimating failed). Valid only for
        # that very cloud, indices object and settings, so a failure is retried
        # when any of them changes; a cloud that comes back from the RAM cache
        # finds its groups' points again.
        self._group_xyz: dict = {}
        self._display_jobs = OneAtATime(self._start_display_thread)
        self._display_thread = None

    def refresh_base_actor(self):
        """Redraw the open cloud (and the overlay scans): after the cloud, the view frame or display settings change."""
        self.win.plotter.remove_actor("base", render=False)
        self.win._n_displayed = 0
        self.win.scans_panel._ms_draw_overlays(render=False)
        if len(self.win.full_points) == 0:
            return
        v = self.win.settings.view
        xyz = to_view_points(self.win._view_frame, self.win.groups_panel._ensure_base_display_xyz())
        self.win._n_displayed = len(xyz)
        self.win.plotter.add_points(
            xyz,
            name="base",
            color=(0.82, 0.82, 0.82),
            point_size=v.base_point_size,
            render_points_as_spheres=False,
            reset_camera=False,
            pickable=True,
        )
        self.win.plotter.render()

    def _clear_active_plane_bbox(self):
        self.win.plotter.remove_actor("active_plane_bbox", render=False)
        self.win.plotter.remove_actor("active_cylinder_overlay", render=False)
        actors = getattr(self.win.plotter, "actors", None) or {}
        for name in list(actors.keys()):
            if str(name).startswith("active_circle_overlay"):
                self.win.plotter.remove_actor(name, render=False)

    def refresh_active_plane_bbox(self, *, render: bool = True) -> None:
        """Redraw the wire overlay of the active fitted plane / cylinder / circle (after the active entity
        or its fit changes outside a model command, e.g. a residual map refresh)."""
        self._clear_active_plane_bbox()
        g = self.win._active_group()
        if g is None or self.win.full_points.size == 0 or len(g.get("indices", [])) == 0:
            if render:
                self.win.plotter.render()
            return

        fit = g.get("fit") or {}
        cylinders = list(fit.get("cylinders") or [])
        circles = list(fit.get("circles") or [])

        if cylinders:
            from cloudet.project.schema import cylinder_from_json

            try:
                cyl = cylinder_from_json(cylinders[0])
            except (KeyError, TypeError, ValueError):
                cyl = None
            if cyl is not None:
                pts = self.win.full_points[g["indices"]]
                # Segment length from projected extent along axis.
                t = (pts - cyl.point) @ cyl.direction
                t0, t1 = float(np.min(t)), float(np.max(t))
                if t1 - t0 < 1.0:
                    t0, t1 = -50.0, 50.0
                p0 = cyl.point + t0 * cyl.direction
                p1 = cyl.point + t1 * cyl.direction
                mesh = _line_tube_mesh(p0, p1, max(cyl.diameter_mm, 1.0))
                if self.win._view_frame is not None:
                    mesh.points = to_view_points(self.win._view_frame, 
                        np.asarray(mesh.points, dtype=np.float64)
                    )
                self.win.plotter.add_mesh(
                    mesh,
                    name="active_cylinder_overlay",
                    style="wireframe",
                    color="#c45c26",
                    line_width=1.5,
                    opacity=0.55,
                    reset_camera=False,
                    pickable=False,
                )
                if render:
                    self.win.plotter.render()
                return

        if circles:
            from cloudet.project.schema import circle_from_json

            active_ci = int(self.win._active_circle_index)
            for entry in circles:
                try:
                    cir = circle_from_json(entry)
                except (KeyError, TypeError, ValueError):
                    continue
                ci = int(entry.get("circle_index", 0))
                n = cir.normal / max(float(np.linalg.norm(cir.normal)), 1e-12)
                tmp = (
                    np.array([1.0, 0.0, 0.0])
                    if abs(n[0]) < 0.9
                    else np.array([0.0, 1.0, 0.0])
                )
                u = np.cross(n, tmp)
                u /= np.linalg.norm(u)
                v = np.cross(n, u)
                theta = np.linspace(0.0, 2.0 * np.pi, 96 if ci == active_ci else 64)
                r = 0.5 * float(cir.diameter_mm)
                ring = cir.center + r * (
                    np.cos(theta)[:, None] * u + np.sin(theta)[:, None] * v
                )
                if self.win._view_frame is not None:
                    ring = to_view_points(self.win._view_frame, ring)
                poly = pv.lines_from_points(ring, close=True)
                is_active = ci == active_ci
                # Active: tube (VTK ignores line_width on polylines). Inactive: thin ring.
                if is_active:
                    stroke_mm = max(1.5, 0.025 * float(cir.diameter_mm))
                    mesh = poly.tube(radius=0.5 * stroke_mm, n_sides=10)
                    self.win.plotter.add_mesh(
                        mesh,
                        name=f"active_circle_overlay_{ci}",
                        color="#c45c26",
                        opacity=0.9,
                        reset_camera=False,
                        pickable=False,
                    )
                else:
                    self.win.plotter.add_mesh(
                        poly,
                        name=f"active_circle_overlay_{ci}",
                        color="#6a8ec0",
                        line_width=1.5,
                        opacity=0.55,
                        reset_camera=False,
                        pickable=False,
                    )

        p = self.win.uv_panel._active_plane_entry()
        if p is None:
            if render:
                self.win.plotter.render()
            return
        aux = self.win._aux(p)  # the u–v cache lives in the entity's aux slot, not in the frozen fit
        if aux.get("uv_basis") is None or aux.get("uv_local_idx") is None:
            if self.win.uv_panel._ensure_plane_uv(g, p) is None:
                if render:
                    self.win.plotter.render()
                return
        basis = self.win._aux(p).get("uv_basis") or {}
        if basis.get("basis") != "minrect" or "lo" not in basis or "hi" not in basis:
            if render:
                self.win.plotter.render()
            return
        u_ax = np.asarray(basis["u"], dtype=np.float64)
        v_ax = np.asarray(basis["v"], dtype=np.float64)
        center = np.asarray(basis["center"], dtype=np.float64)
        lo = np.asarray(basis["lo"], dtype=np.float64).copy()
        hi = np.asarray(basis["hi"], dtype=np.float64).copy()
        n_ax = np.asarray(plane_from_json(p).normal, dtype=np.float64)
        n_ax = n_ax / max(float(np.linalg.norm(n_ax)), 1e-12)
        if float(np.dot(np.cross(u_ax, v_ax), n_ax)) < 0:
            v_ax = -v_ax
            lo[1], hi[1] = -hi[1], -lo[1]
        span = np.maximum(hi - lo, 1e-6)
        pad = np.maximum(0.01 * span, 0.2)
        mad = float(p.get("mad_sigma_mm", 0.05))
        pad[2] = max(float(pad[2]), 3.0 * mad, 0.15)
        lo = lo - pad
        hi = hi + pad
        box = pv.Box(bounds=(float(lo[0]), float(hi[0]),
                             float(lo[1]), float(hi[1]),
                             float(lo[2]), float(hi[2])))
        tf = np.eye(4, dtype=np.float64)
        tf[:3, 0] = u_ax
        tf[:3, 1] = v_ax
        tf[:3, 2] = n_ax
        tf[:3, 3] = center
        box.transform(tf, inplace=True)
        if self.win._view_frame is not None:
            box.points = to_view_points(self.win._view_frame, np.asarray(box.points, dtype=np.float64))
        self.win.plotter.add_mesh(
            box,
            name="active_plane_bbox",
            style="wireframe",
            color="#1a4a9a",
            line_width=2.5,
            reset_camera=False,
            pickable=False,
        )
        if render:
            self.win.plotter.render()

    def refresh_group_actors(self):
        """Redraw every group actor (display settings or the view frame changed)."""
        self._group_actor_state = {}
        self._sync_group_actors()

    def _remove_group_actors(self):
        for gid in list(self._group_actor_state):
            self.win.plotter.remove_actor(f"group_{gid:03d}", render=False)
        self._group_actor_state = {}

    def _sync_group_actors(self):
        """Add, remove or redraw group actors so they match the open scan's groups.

        Only groups whose points, visibility or active state changed are redrawn.
        A large group whose display points are not ready is decimated in the
        background; its actor appears when they arrive.

        Rules: every group actor on screen is in ``_group_actor_state`` (so
        it is removed when its group or scan goes away); a group without
        display points has no actor; the background job always decimates
        what is missing *now*.
        """
        state = self._group_actor_state
        new_state = {}
        missing = []
        self._prune_group_xyz()
        for g in self.win.groups:
            key = (
                g["indices"],
                self._group_actor_visible(g),
                g["id"] == self.win.active_group_id,
                self.win._view_frame,
                self.win.full_points,
            )
            old = state.get(g["id"])
            if old is not None and old[1:3] == key[1:3] and all(
                old[i] is key[i] for i in (0, 3, 4)
            ):
                new_state[g["id"]] = key
                continue
            if self._refresh_group_actor(g):
                new_state[g["id"]] = key
            else:
                missing.append((g["id"], g["indices"]))
        for gid in set(state) - set(new_state):
            self.win.plotter.remove_actor(f"group_{gid:03d}", render=False)
        self._group_actor_state = new_state
        if missing:
            self._display_jobs.request(
                _GroupDisplayJob(self.win.full_points, missing, self._group_display_settings())
            )
        else:
            self._display_jobs.cancel()
        self.win.plotter.render()

    def _prune_group_xyz(self) -> None:
        """Drop entries of freed clouds, and of the open cloud's groups that changed or went away."""
        keep = {}
        for (cid, gid), e in self._group_xyz.items():
            cloud = e[0]()
            if cloud is None or cid != id(cloud):
                continue
            if cloud is self.win.full_points and not self._is_current(gid, e[1], cloud):
                continue
            keep[(cid, gid)] = e
        self._group_xyz = keep

    def _is_current(self, gid, indices, points) -> bool:
        """Whether ``(gid, indices, points)`` is a group of the open scan as shown now."""
        if points is not self.win.full_points:
            return False
        g = self.win._get_group(gid)
        return g is not None and g["indices"] is indices

    def _group_display_settings(self) -> tuple:
        v = self.win.settings.view
        return (float(v.display_voxel_size_mm), int(v.display_max_points), str(v.display_downsample_backend))

    def _cached_group_xyz(self, g):
        e = self._group_xyz.get((id(self.win.full_points), g["id"]))
        if (
            e is not None
            and e[0]() is self.win.full_points
            and e[1] is g["indices"]
            and e[2] == self._group_display_settings()
        ):
            return e[3]
        return None

    def _remember_group_xyz(self, gid, indices, points, settings, xyz) -> None:
        self._group_xyz[(id(points), gid)] = (weakref.ref(points), indices, settings, xyz)

    def _finish_background(self) -> None:
        """Drop wanted group displays and wait for a running job (window closing)."""
        self._display_jobs.cancel()
        thread = self._display_thread
        if thread is not None:
            thread.wait()

    def _start_display_thread(self, job: _GroupDisplayJob) -> None:
        worker = _GroupDisplayWorker(job, parent=self.win)
        worker.built.connect(self._on_group_display_built)
        worker.finished.connect(worker.deleteLater)
        self._display_thread = worker
        worker.start()

    def _on_group_display_built(self, job: _GroupDisplayJob, out: dict) -> None:
        self._display_thread = None
        # The next job is decided by the sync below from what is missing now,
        # not by the request that waited (it may be partly done by this one).
        self._display_jobs.cancel()
        self._display_jobs.done(job)
        settings = self._group_display_settings()
        current = [(gid, idx) for gid, idx in job.items
                   if job.settings == settings and self._is_current(gid, idx, job.points)]
        failed = [out[gid] for gid, _ in current if isinstance(out.get(gid), str)]
        if failed:  # those groups are shown without colour until they or the settings change
            self.win._status(f"group display failed: {failed[0]}")
        for gid, idx in current:  # keep only results for groups shown as they are now
            if gid in out:
                self._remember_group_xyz(gid, idx, job.points, job.settings, out[gid])
        with self.win._rendering_held():
            self._sync_group_actors()  # starts whatever is still missing

    def _group_actor_visible(self, g) -> bool:
        solo = self.win.solo_cb is not None and self.win.solo_cb.isChecked()
        return bool(g["visible"]) and not (solo and g["id"] != self.win.active_group_id)

    def _refresh_group_actor(self, g) -> bool:
        """Redraw one group's actor; False if its display points are not ready yet."""
        name = f"group_{g['id']:03d}"
        if not self._group_actor_visible(g) or len(self.win.full_points) == 0:
            self.win.plotter.remove_actor(name, render=False)
            return True
        xyz = self._cached_group_xyz(g)
        if isinstance(xyz, str):  # decimating failed for these points and settings (reported)
            self.win.plotter.remove_actor(name, render=False)
            return True
        if xyz is None:
            if len(g["indices"]) > SYNC_GROUP_DISPLAY_POINTS:
                self.win.plotter.remove_actor(name, render=False)  # it is not tracked while pending
                return False
            settings = self._group_display_settings()
            xyz = _group_display_xyz(self.win.full_points, g["indices"], settings)
            self._remember_group_xyz(g["id"], g["indices"], self.win.full_points, settings, xyz)
        self.win.plotter.remove_actor(name, render=False)
        v = self.win.settings.view
        xyz = to_view_points(self.win._view_frame, xyz)
        active = g["id"] == self.win.active_group_id
        color = tuple(float(c) for c in g["color"])
        self.win.plotter.add_points(
            xyz,
            name=name,
            color=color,
            point_size=v.active_point_size if active else v.inactive_point_size,
            render_points_as_spheres=False,
            reset_camera=False,
            pickable=False,  # always pick on the base cloud (depth layers)
        )
        return True

    def _set_actor_point_sizes_only(self):
        """Update point sizes via VTK properties (no point re-upload): the cloud, the groups and the overlays."""
        v = self.win.settings.view
        actors = getattr(self.win.plotter, "actors", None) or {}
        base = actors.get("base")
        if base is not None:
            base.GetProperty().SetPointSize(float(v.base_point_size))
        for g in self.win.groups:
            actor = actors.get(f"group_{g['id']:03d}")
            if actor is None:
                continue
            size = (
                v.active_point_size
                if g["id"] == self.win.active_group_id
                else v.inactive_point_size
            )
            actor.GetProperty().SetPointSize(float(size))
        self.win.scans_panel.apply_overlay_point_sizes()
        self.win.plotter.render()

    # ------------------------------------------------------------------
    # picking / groups
    # ------------------------------------------------------------------

