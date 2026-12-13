"""Prepare Mark clouds and outlines for the common scene."""

from __future__ import annotations
import weakref
from dataclasses import replace

import numpy as np
import pyvista as pv

from cloudet.core.neighbors import display_xyz
from cloudet.core.plane_outline import outline
from cloudet.data.schema import plane_from_json
from cloudet.mark.constants import SYNC_GROUP_DISPLAY_POINTS
from cloudet.gui.common.jobs import JobPurpose, RequestOptions
from cloudet.gui.common.face_regions import face_regions
from cloudet.gui.common.errors import report_exception
from cloudet.gui.common.scene_content import CloudMark, MeshMark
from cloudet.gui.mark.sticker_geometry import sticker_ring
from cloudet.gui.project_selection import PlaneKey

# Estimate display hulls without bringing all full-resolution points into each gesture.
PLANE_OUTLINE_SAMPLE_POINTS = 4_096
SELECTED_PLANE_OUTLINE_COLOUR = "#168362"


class _PlaneDisplayJob:
    """Display points wanted for some planes of one cloud (compared by identity)."""

    __slots__ = ("points", "items", "settings")

    def __init__(self, points, items, settings):
        self.points = points
        self.items = tuple(items)  # (gid, indices)
        self.settings = settings

    def __eq__(self, other):
        return (
            isinstance(other, _PlaneDisplayJob)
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


def _plane_display_xyz(points, indices, settings) -> np.ndarray:
    voxel, max_points, backend = settings
    return display_xyz(points[indices], voxel, max_points, backend=backend)


def _decimate_planes(job):
    displays = {}
    for plane_id, indices in job.items:
        try:
            displays[plane_id] = _plane_display_xyz(job.points, indices, job.settings)
        except Exception as error:  # one plane's failure does not fail the others
            report_exception(error, f"display points of plane {plane_id}")
            displays[plane_id] = f"{type(error).__name__}: {error}"
    return displays


class RenderPanel:
    """Reuse display clouds and outlines until their source geometry changes."""

    def __init__(self, page):
        self.page = page  # the main window: shared state and services
        # Display points per plane: (id(cloud), gid) -> (weakref to cloud, indices,
        # settings, xyz, or the error text if decimating failed). Valid only for
        # that very cloud, indices object and settings, so a failure is retried
        # when any of them changes; a cloud that comes back from the RAM cache
        # finds its planes' points again.
        self._plane_xyz: dict = {}
        self._display_jobs = page.window().job_queue.latest(
            JobPurpose.DISPLAY_POINTS, lambda job: lambda _job: _decimate_planes(job),
            self._on_plane_display_built, options=RequestOptions(report_as="display points"),
        )
        self._base = None
        self._base_key = None
        self._box_key = None
        self._outlines = ()
        self._plane_marks = {}
        self._plane_regions = {}

    def scene_geometry(self):
        """Return the base cloud, coloured planes and active outlines."""
        self._sync_base()
        self._sync_planes()
        self._sync_active_box()
        clouds = (self._base,) if self._base is not None else ()
        clouds += tuple(cloud for _, cloud in self._plane_marks.values() if cloud is not None)
        return clouds, self._outlines

    def selectable_planes(self):
        """Return outlines and click targets for the visible plane clouds."""
        project = self.page.window().project_state
        scan = project.mark.open_sid if project.mark is not None else None
        selection = project.selection.mark_plane_ids(scan)
        names = {plane["id"]: plane["name"] for plane in self.page.edits.planes}
        strokes, meshes, targets = [], [], []
        prepared = {}
        for plane_id, (_, cloud) in self._plane_marks.items():
            if cloud is None:
                continue
            selected = plane_id in selection
            previous = self._plane_regions.get(plane_id)
            if previous is not None and previous[0] is cloud.points:
                _, polygon, was_selected, old_name, geometry = previous
            else:
                polygon = _display_outline(cloud.points)
                was_selected, old_name, geometry = None, None, None
            title = names[plane_id]
            if selected != was_selected or title != old_name:
                colour = SELECTED_PLANE_OUTLINE_COLOUR if selected else cloud.colour
                geometry = face_regions(("mark plane", plane_id), PlaneKey(scan, plane_id), title, (polygon,), colour, selected,
                                        np.asarray, fitted=True, region_selectable=True)
            prepared[plane_id] = (cloud.points, polygon, selected, title, geometry)
            for result, component in zip((strokes, meshes, targets), geometry):
                result.extend(component)
        self._plane_regions = prepared
        return tuple(strokes), tuple(meshes), tuple(targets)

    def _sync_base(self):
        points = self.page.state.full_points
        if not len(points):
            self._base = None
            self._base_key = None
            self.page.state.set_display_point_count(0)
            return
        display = self.page.state.base_display_xyz
        if display is None:
            return
        size = float(self.page.state.view_settings.base_point_size)
        key = (_ref(points), _ref(display))
        old = self._base_key
        if old is not None and old[0]() is points and old[1]() is display:
            if self._base.size != size:
                self._base = replace(self._base, size=size)
            return
        self._base = CloudMark("base", display, (0.82, 0.82, 0.82), size, name="base", pickable=True)
        self._base_key = key
        self.page.state.set_display_point_count(len(display))

    def _sync_active_box(self):
        """Keep the active outline until its plane, basis or selection changes."""
        g = self.page.edits.active_plane()
        points = self.page.state.full_points
        key = None
        if g is not None and len(points) and len(g.get("indices", [])):
            p = self.page.face.active_plane_entry()
            basis = None if p is None else self.page.edits.aux_peek(p).get("uv_basis")
            selection = self.page.window().project_state.mark.view()
            key = (g["id"], _ref(g["indices"]), _ref(g.get("fit")), _ref(basis), _ref(points),
                   (selection.focus, selection.circle_index))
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
        """Drop plane display requests when leaving the project."""
        self._display_jobs.cancel()

    def _active_outlines(self, plane):
        outlines = []
        selection = self.page.window().project_state.mark.view()
        for entry in (plane.get("fit") or {}).get("circles") or []:
            active = selection.focus == "circle" and int(entry.get("circle_index", 0)) == selection.circle_index
            if (outline := self._circle_outline(entry, active=active)) is not None:
                outlines.append(outline)
        plane = self.page.face.active_plane_entry()
        if plane is not None and (box := self._plane_box(plane)) is not None:
            outlines.append(box)
        return tuple(outlines)

    def _circle_outline(self, entry, *, active):
        """A circle as a ring: the active one a tube (VTK ignores line_width on polylines), others thin."""
        shape = sticker_ring(entry, 96 if active else 64)
        if shape is None:
            return None
        cir, ring = shape
        ci = int(entry.get("circle_index", 0))
        poly = pv.lines_from_points(ring, close=True)
        name = f"active_circle_overlay_{ci}"
        if active:
            stroke_mm = max(1.5, 0.025 * float(cir.diameter_mm))
            return MeshMark(name, poly.tube(radius=0.5 * stroke_mm, n_sides=10), "#c45c26",
                            opacity=0.9, name=name)
        return MeshMark(name, poly, "#6a8ec0", width=1.5, opacity=0.55, name=name)

    def _plane_box(self, p):
        """The active plane's u–v box (the residual map's minimal rectangle, padded; its height ±3 MAD)."""
        basis = self.page.edits.aux_peek(p).get("uv_basis") or {}  # the u-v cache lives in the aux slot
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
        return MeshMark("active_plane_bbox", box, "#1a4a9a", width=2.5,
                        style="wireframe", name="active_plane_bbox")

    def _sync_planes(self):
        """Keep unchanged plane clouds and prepare the missing display points."""
        marks = {}
        missing = []
        self._prune_plane_xyz()
        view = self.page.state.view_settings
        settings = self._plane_display_settings()
        for plane in self.page.edits.planes:
            plane_id = plane["id"]
            if not self._plane_visible(plane):
                continue
            active = plane_id == self.page.edits.active_plane_id
            size = float(view.active_point_size if active else view.inactive_point_size)
            previous = self._plane_marks.get(plane_id)
            key = (_ref(plane["indices"]), _ref(self.page.state.full_points), settings)
            if previous is not None:
                old_key, cloud = previous
                same_inputs = (old_key[0]() is plane["indices"] and old_key[1]() is self.page.state.full_points
                               and old_key[2:] == key[2:])
                if same_inputs:
                    marks[plane_id] = (old_key, cloud if cloud is None or cloud.size == size else
                                       replace(cloud, size=size))
                    continue
            xyz = self._plane_display(plane, settings)
            if xyz is None:
                missing.append((plane_id, plane["indices"]))
            elif isinstance(xyz, str):
                marks[plane_id] = (key, None)
            else:
                name = f"plane_{plane_id:03d}"
                colour = tuple(float(component) for component in plane["color"])
                cloud = CloudMark(plane_id, xyz, colour, size, name=name)
                marks[plane_id] = (key, cloud)
        self._plane_marks = marks
        # The current batch may fill some of the new request. Recheck what's needed on completion.
        if missing and self._display_jobs.worker is None:
            self._display_jobs.request(_PlaneDisplayJob(self.page.state.full_points, missing, settings))

    def _prune_plane_xyz(self) -> None:
        """Drop entries of freed clouds, and of the open cloud's planes that changed or went away."""
        keep = {}
        for (cid, gid), e in self._plane_xyz.items():
            cloud = e[0]()
            if cloud is None or cid != id(cloud):
                continue
            if cloud is self.page.state.full_points and not self._is_current(gid, e[1], cloud):
                continue
            keep[(cid, gid)] = e
        self._plane_xyz = keep

    def _is_current(self, gid, indices, points) -> bool:
        """Whether ``(gid, indices, points)`` is a plane of the open scan as shown now."""
        if points is not self.page.state.full_points:
            return False
        g = self.page.edits.get_plane(gid)
        return g is not None and g["indices"] is indices

    def _plane_display_settings(self) -> tuple:
        v = self.page.state.view_settings
        return (float(v.display_voxel_size_mm), int(v.display_max_points), str(v.display_downsample_backend))

    def _cached_plane_xyz(self, g):
        e = self._plane_xyz.get((id(self.page.state.full_points), g["id"]))
        if (
            e is not None
            and e[0]() is self.page.state.full_points
            and e[1] is g["indices"]
            and e[2] == self._plane_display_settings()
        ):
            return e[3]
        return None

    def _remember_plane_xyz(self, gid, indices, points, settings, xyz) -> None:
        self._plane_xyz[(id(points), gid)] = (weakref.ref(points), indices, settings, xyz)

    def _on_plane_display_built(self, job: _PlaneDisplayJob, worker) -> None:
        if worker.error is not None:
            return
        out = worker.result
        settings = self._plane_display_settings()
        current = [(gid, idx) for gid, idx in job.items
                   if job.settings == settings and self._is_current(gid, idx, job.points)]
        failed = [out[gid] for gid, _ in current if isinstance(out.get(gid), str)]
        if failed:  # those planes are shown without colour until they or the settings change
            self.page.window().status(f"plane display failed: {failed[0]}", workspace="mark")
        for gid, idx in current:  # keep only results for planes shown as they are now
            if gid in out:
                self._remember_plane_xyz(gid, idx, job.points, job.settings, out[gid])
        self.page.state.view_inputs_changed()  # draws them, and starts whatever is still missing

    def _plane_visible(self, plane):
        solo = self.page.browser.solo_cb.isChecked()
        return bool(len(self.page.state.full_points) and plane["visible"]
                    and not (solo and plane["id"] != self.page.edits.active_plane_id))

    def _plane_display(self, plane, settings):
        xyz = self._cached_plane_xyz(plane)
        if xyz is not None or len(plane["indices"]) > SYNC_GROUP_DISPLAY_POINTS:
            return xyz
        xyz = _plane_display_xyz(self.page.state.full_points, plane["indices"], settings)
        self._remember_plane_xyz(plane["id"], plane["indices"], self.page.state.full_points, settings, xyz)
        return xyz



def _display_outline(points):
    if len(points) <= PLANE_OUTLINE_SAMPLE_POINTS:
        return outline(points)
    stride = (len(points) + PLANE_OUTLINE_SAMPLE_POINTS - 1) // PLANE_OUTLINE_SAMPLE_POINTS
    extremes = np.r_[np.argmin(points, axis=0), np.argmax(points, axis=0)]
    return outline(np.vstack((points[::stride], points[extremes])))
