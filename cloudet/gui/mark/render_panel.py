"""Prepare Mark clouds and outlines for the common scene."""

from __future__ import annotations
import weakref
from dataclasses import replace

import numpy as np
import pyvista as pv

from cloudet.core.neighbors import display_xyz
from cloudet.data.schema import plane_from_json
from cloudet.mark.constants import SYNC_GROUP_DISPLAY_POINTS
from cloudet.gui.common.jobs import JobPurpose
from cloudet.gui.common.errors import report_exception
from cloudet.gui.common.one_at_a_time import OneAtATime
from cloudet.gui.common.coordinates import to_view_points
from cloudet.gui.common.scene_content import CloudMark, MeshMark
from cloudet.gui.mark.state import frame_key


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


def _decimate_groups(job):
    displays = {}
    for group_id, indices in job.items:
        try:
            displays[group_id] = _group_display_xyz(job.points, indices, job.settings)
        except Exception as error:  # one group's failure does not fail the others
            report_exception(error, f"display points of group {group_id}")
            displays[group_id] = f"{type(error).__name__}: {error}"
    return displays


class RenderPanel:
    """Reuse display clouds and outlines until their source geometry changes."""

    def __init__(self, win):
        self.win = win  # the main window: shared state and services
        # Display points per group: (id(cloud), gid) -> (weakref to cloud, indices,
        # settings, xyz, or the error text if decimating failed). Valid only for
        # that very cloud, indices object and settings, so a failure is retried
        # when any of them changes; a cloud that comes back from the RAM cache
        # finds its groups' points again.
        self._group_xyz: dict = {}
        self._display_jobs = OneAtATime(self._start_display)
        self._base = None
        self._base_key = None
        self._box_key = None
        self._outlines = ()
        self._group_marks = {}

    @property
    def display_pending(self):
        """Whether a group's display points are still being prepared."""
        return self._display_jobs.running is not None

    def scene_geometry(self):
        """Return the base cloud, coloured groups and active outlines."""
        self._sync_base()
        self._sync_groups()
        self._sync_active_box()
        clouds = (self._base,) if self._base is not None else ()
        clouds += tuple(cloud for _, cloud in self._group_marks.values() if cloud is not None)
        return clouds, self._outlines

    def _sync_base(self):
        points = self.win.state.full_points
        if not len(points):
            self._base = None
            self._base_key = None
            self.win.state.set_display_point_count(0)
            return
        display = self.win.state.base_display_xyz
        if display is None:
            return
        frame = self.win.state.view_frame
        size = float(self.win.state.settings.view.base_point_size)
        key = (_ref(points), _ref(display), frame_key(frame))
        old = self._base_key
        if old is not None and old[0]() is points and old[1]() is display and old[2] == key[2]:
            if self._base.size != size:
                self._base = replace(self._base, size=size)
            return
        xyz = to_view_points(frame, display)
        self._base = CloudMark("base", xyz, (0.82, 0.82, 0.82), size, name="base", pickable=True)
        self._base_key = key
        self.win.state.set_display_point_count(len(xyz))

    def _sync_active_box(self):
        """Keep the active outline until its group, basis or selection changes."""
        g = self.win.edits.active_group()
        points = self.win.state.full_points
        key = None
        if g is not None and len(points) and len(g.get("indices", [])):
            p = self.win.uv_panel.active_plane_entry()
            basis = None if p is None else self.win.edits.aux_peek(p).get("uv_basis")
            selection = self.win.outer.project_state.mark.view()
            key = (g["id"], _ref(g["indices"]), _ref(g.get("fit")), _ref(basis), _ref(points),
                   (selection.focus, selection.plane_index, selection.circle_index), frame_key(self.win.state.view_frame))
        old = self._box_key
        if old is None and key is None:
            return
        if old is not None and key is not None and old[0] == key[0] and all(
                old[index]() is key[index]() for index in (1, 2, 3, 4)) and old[5:] == key[5:]:
            return
        self._outlines = self._active_outlines(g) if key is not None else ()
        self._box_key = key

    def reset_plane_box(self):
        """Forget the outlines belonging to the previous scan."""
        self._outlines = ()
        self._box_key = None

    def finish_background(self):
        """Drop group display requests when leaving the project."""
        self._display_jobs.cancel()

    def _active_outlines(self, group):
        outlines = []
        for entry in (group.get("fit") or {}).get("circles") or []:
            active = int(entry.get("circle_index", 0)) == self.win.outer.project_state.mark.view().circle_index
            if (outline := self._circle_outline(entry, active=active)) is not None:
                outlines.append(outline)
        plane = self.win.uv_panel.active_plane_entry()
        if plane is not None and (box := self._plane_box(plane)) is not None:
            outlines.append(box)
        return tuple(outlines)

    def _to_view(self, mesh):
        """``mesh`` moved into the view frame (when there is one)."""
        if self.win.state.view_frame is not None:
            mesh.points = to_view_points(self.win.state.view_frame, np.asarray(mesh.points, dtype=np.float64))
        return mesh

    def _circle_outline(self, entry, *, active):
        """A circle as a ring: the active one a tube (VTK ignores line_width on polylines), others thin."""
        from cloudet.data.schema import circle_from_json

        try:
            cir = circle_from_json(entry)
        except (KeyError, TypeError, ValueError):
            return
        ci = int(entry.get("circle_index", 0))
        n = cir.normal / max(float(np.linalg.norm(cir.normal)), 1e-12)
        u = np.cross(n, np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0]))
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        theta = np.linspace(0.0, 2.0 * np.pi, 96 if active else 64)
        ring = cir.center + 0.5 * float(cir.diameter_mm) * (np.cos(theta)[:, None] * u + np.sin(theta)[:, None] * v)
        if self.win.state.view_frame is not None:
            ring = to_view_points(self.win.state.view_frame, ring)
        poly = pv.lines_from_points(ring, close=True)
        name = f"active_circle_overlay_{ci}"
        if active:
            stroke_mm = max(1.5, 0.025 * float(cir.diameter_mm))
            return MeshMark(name, poly.tube(radius=0.5 * stroke_mm, n_sides=10), "#c45c26",
                            opacity=0.9, name=name)
        return MeshMark(name, poly, "#6a8ec0", width=1.5, opacity=0.55, name=name)

    def _plane_box(self, p):
        """The active plane's u–v box (the residual map's minimal rectangle, padded; its height ±3 MAD)."""
        basis = self.win.edits.aux_peek(p).get("uv_basis") or {}  # the u-v cache lives in the aux slot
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
        pad = np.maximum(0.01 * np.maximum(hi - lo, 1e-6), 0.2)
        pad[2] = max(float(pad[2]), 3.0 * float(p.get("mad_sigma_mm", 0.05)), 0.15)
        lo, hi = lo - pad, hi + pad
        box = pv.Box(bounds=(float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), float(lo[2]), float(hi[2])))
        tf = np.eye(4, dtype=np.float64)
        tf[:3, 0], tf[:3, 1], tf[:3, 2], tf[:3, 3] = u_ax, v_ax, n_ax, center
        box.transform(tf, inplace=True)
        return MeshMark("active_plane_bbox", self._to_view(box), "#1a4a9a", width=2.5,
                        style="wireframe", name="active_plane_bbox")

    def _sync_groups(self):
        """Keep unchanged group clouds and prepare the missing display points."""
        marks = {}
        missing = []
        self._prune_group_xyz()
        view = self.win.state.settings.view
        settings = self._group_display_settings()
        frame = frame_key(self.win.state.view_frame)
        for group in self.win.edits.groups:
            group_id = group["id"]
            if not self._group_visible(group):
                continue
            active = group_id == self.win.edits.active_group_id
            size = float(view.active_point_size if active else view.inactive_point_size)
            previous = self._group_marks.get(group_id)
            key = (_ref(group["indices"]), _ref(self.win.state.full_points), frame, settings)
            if previous is not None:
                old_key, cloud = previous
                same_inputs = (old_key[0]() is group["indices"] and old_key[1]() is self.win.state.full_points
                               and old_key[2:] == key[2:])
                if same_inputs:
                    marks[group_id] = (old_key, cloud if cloud is None or cloud.size == size else
                                       replace(cloud, size=size))
                    continue
            xyz = self._group_display(group, settings)
            if xyz is None:
                missing.append((group_id, group["indices"]))
            elif isinstance(xyz, str):
                marks[group_id] = (key, None)
            else:
                name = f"group_{group_id:03d}"
                colour = tuple(float(component) for component in group["color"])
                cloud = CloudMark(group_id, to_view_points(self.win.state.view_frame, xyz), colour, size, name=name)
                marks[group_id] = (key, cloud)
        self._group_marks = marks
        if missing:
            self._display_jobs.request(_GroupDisplayJob(self.win.state.full_points, missing, settings))
        else:
            self._display_jobs.cancel()

    def _prune_group_xyz(self) -> None:
        """Drop entries of freed clouds, and of the open cloud's groups that changed or went away."""
        keep = {}
        for (cid, gid), e in self._group_xyz.items():
            cloud = e[0]()
            if cloud is None or cid != id(cloud):
                continue
            if cloud is self.win.state.full_points and not self._is_current(gid, e[1], cloud):
                continue
            keep[(cid, gid)] = e
        self._group_xyz = keep

    def _is_current(self, gid, indices, points) -> bool:
        """Whether ``(gid, indices, points)`` is a group of the open scan as shown now."""
        if points is not self.win.state.full_points:
            return False
        g = self.win.edits.get_group(gid)
        return g is not None and g["indices"] is indices

    def _group_display_settings(self) -> tuple:
        v = self.win.state.settings.view
        return (float(v.display_voxel_size_mm), int(v.display_max_points), str(v.display_downsample_backend))

    def _cached_group_xyz(self, g):
        e = self._group_xyz.get((id(self.win.state.full_points), g["id"]))
        if (
            e is not None
            and e[0]() is self.win.state.full_points
            and e[1] is g["indices"]
            and e[2] == self._group_display_settings()
        ):
            return e[3]
        return None

    def _remember_group_xyz(self, gid, indices, points, settings, xyz) -> None:
        self._group_xyz[(id(points), gid)] = (weakref.ref(points), indices, settings, xyz)

    def _start_display(self, job: _GroupDisplayJob) -> None:
        self.win.outer.job_queue.launch(
            JobPurpose.DISPLAY_POINTS,
            lambda _cancelled: _decimate_groups(job), lambda worker: self._on_group_display_built(job, worker),
        )

    def _on_group_display_built(self, job: _GroupDisplayJob, worker) -> None:
        # The next job is decided by the sync below from what is missing now,
        # not by the request that waited (it may be partly done by this one).
        self._display_jobs.cancel()
        self._display_jobs.done(job)
        if worker.error is not None:
            report_exception(worker.error, "display points")
            return
        out = worker.result
        settings = self._group_display_settings()
        current = [(gid, idx) for gid, idx in job.items
                   if job.settings == settings and self._is_current(gid, idx, job.points)]
        failed = [out[gid] for gid, _ in current if isinstance(out.get(gid), str)]
        if failed:  # those groups are shown without colour until they or the settings change
            self.win.outer.status(f"group display failed: {failed[0]}", workspace="mark")
        for gid, idx in current:  # keep only results for groups shown as they are now
            if gid in out:
                self._remember_group_xyz(gid, idx, job.points, job.settings, out[gid])
        self.win.state.view_inputs_changed()  # draws them, and starts whatever is still missing

    def _group_visible(self, group):
        solo = self.win.solo_cb is not None and self.win.solo_cb.isChecked()
        return bool(len(self.win.state.full_points) and group["visible"]
                    and not (solo and group["id"] != self.win.edits.active_group_id))

    def _group_display(self, group, settings):
        xyz = self._cached_group_xyz(group)
        if xyz is not None or len(group["indices"]) > SYNC_GROUP_DISPLAY_POINTS:
            return xyz
        xyz = _group_display_xyz(self.win.state.full_points, group["indices"], settings)
        self._remember_group_xyz(group["id"], group["indices"], self.win.state.full_points, settings, xyz)
        return xyz
