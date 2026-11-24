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
from cloudet.ui.window_state import frame_key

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


def _ref(x):
    """A weak reference to ``x`` (calling it gives ``x``, or None once freed); None for None."""
    if x is None:
        return lambda: None
    try:
        return weakref.ref(x)
    except TypeError:  # not weakly referable (e.g. a frozen mapping): held, it is small
        return lambda x=x: x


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

    # -- the view made to match its inputs (design notes) ----------------
    # Keys of what is drawn hold the inputs they were drawn from weakly (_ref): a cloud its
    # owner let go is freed even while a batched switch has not synced yet.
    _base_key: tuple | None = None
    _box_key: tuple | None = None

    def sync_view(self) -> None:
        """Make the open cloud, the group actors and the active entity's outline match their inputs
        (win._view_inputs_changed calls it): only what changed is redrawn, and the view renders only
        if something was. It never writes an input and never pumps the event loop."""
        if self.win.plotter is None:
            return
        changed = self._sync_base()
        changed = self._sync_group_actors() or changed
        changed = self._sync_active_box() or changed
        if changed:
            self.win.plotter.render()

    def _sync_base(self) -> bool:
        points = self.win.full_points
        if len(points) == 0:
            if self._base_key is None:
                return False
            self.win.plotter.remove_actor("base", render=False)
            self.win._n_displayed = 0
            self._base_key = None
            return True
        display = self.win._base_display_xyz
        if display is None:  # not prepared yet (win._view_prepare makes it): what is drawn stays
            return False
        v = self.win.settings.view
        frame = self.win._view_frame
        key = (_ref(points), _ref(display), frame_key(frame), float(v.base_point_size))
        old = self._base_key
        if old is not None and old[0]() is points and old[1]() is display and old[2] == key[2]:
            if old[3] == key[3]:
                return False
            actor = (getattr(self.win.plotter, "actors", None) or {}).get("base")
            if actor is not None:  # the point size only: no re-upload
                actor.GetProperty().SetPointSize(key[3])
                self._base_key = key
                return True
        xyz = to_view_points(frame, display)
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
        self._base_key = key
        return True

    def _sync_active_box(self) -> bool:
        """The active fitted entity's outline, keyed by everything :meth:`_draw_active_box` reads."""
        g = self.win._active_group()
        points = self.win.full_points
        key = None
        if g is not None and len(points) and len(g.get("indices", [])):
            p = self.win.uv_panel._active_plane_entry()
            basis = None if p is None else self.win._aux_peek(p).get("uv_basis")
            key = (g["id"], _ref(g["indices"]), _ref(g.get("fit")), _ref(basis), _ref(points),
                   (self.win._tree_focus, self.win._active_plane_index, self.win._active_cylinder_index,
                    self.win._active_circle_index), frame_key(self.win._view_frame))
        old = self._box_key
        if old is None and key is None:
            return False
        if old is not None and key is not None and old[0] == key[0] and all(
                old[i]() is key[i]() for i in (1, 2, 3, 4)) and old[5:] == key[5:]:
            return False
        self._clear_active_plane_bbox()
        if key is not None:
            self._draw_active_box(g)
        self._box_key = key
        return True

    def _clear_active_plane_bbox(self):
        self.win.plotter.remove_actor("active_plane_bbox", render=False)
        self.win.plotter.remove_actor("active_cylinder_overlay", render=False)
        actors = getattr(self.win.plotter, "actors", None) or {}
        for name in list(actors.keys()):
            if str(name).startswith("active_circle_overlay"):
                self.win.plotter.remove_actor(name, render=False)

    def _draw_active_box(self, g) -> None:
        """Draw the wire overlay of group ``g``'s active fitted plane / cylinder / circle (from what is
        prepared: a plane's u-v box only once the residual map made its basis)."""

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
            return
        basis = self.win._aux_peek(p).get("uv_basis") or {}  # the u-v cache lives in the aux slot
        if basis.get("basis") != "minrect" or "lo" not in basis or "hi" not in basis:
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

    def _sync_group_actors(self) -> bool:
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
        changed = False
        self._prune_group_xyz()
        v = self.win.settings.view
        settings = self._group_display_settings()
        sizes = (float(v.active_point_size), float(v.inactive_point_size))
        frame = frame_key(self.win._view_frame)
        actors = getattr(self.win.plotter, "actors", None) or {}
        for g in self.win.groups:
            active = g["id"] == self.win.active_group_id
            key = (_ref(g["indices"]), self._group_actor_visible(g), active, frame, _ref(self.win.full_points),
                   settings, sizes)
            old = state.get(g["id"])
            if (old is not None and old[0]() is g["indices"] and old[1:4] == key[1:4]
                    and old[4]() is self.win.full_points and old[5] == key[5]):
                if old[6] != key[6]:  # point sizes only: no re-upload
                    actor = actors.get(f"group_{g['id']:03d}")
                    if actor is not None:
                        actor.GetProperty().SetPointSize(sizes[0] if active else sizes[1])
                    changed = True
                new_state[g["id"]] = key
                continue
            changed = True
            if self._refresh_group_actor(g):
                new_state[g["id"]] = key
            else:
                missing.append((g["id"], g["indices"]))
        for gid in set(state) - set(new_state):
            self.win.plotter.remove_actor(f"group_{gid:03d}", render=False)
            changed = True
        self._group_actor_state = new_state
        if missing:
            self._display_jobs.request(
                _GroupDisplayJob(self.win.full_points, missing, self._group_display_settings())
            )
        else:
            self._display_jobs.cancel()
        return changed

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
        self.win._view_inputs_changed()  # draws them, and starts whatever is still missing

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

    # ------------------------------------------------------------------
    # picking / groups
    # ------------------------------------------------------------------

