"""The reduction's entities in the 3D view: planes, axes and points, the FRAME triad, their labels,
and the live preview of the step being set up. Reads ``win.reduction`` and ``win.view_frame``; draws
on ``win.plotter``; the Reduce panel says what is selected."""

from __future__ import annotations

import numpy as np
import pyvista as pv

from cloudet.reduction.frame import (
    ALIGNED_ENTITY_IDS,
    ALIGNED_LABELS,
    ALIGNED_ORIGIN_ID,
    is_aligned_axis_id,
    is_aligned_id,
    is_aligned_origin_id,
    is_aligned_plane_id,
)
from cloudet.reduction.geometry import axis_arrow_points, line_segment_points, plane_patch_corners
from cloudet.ui.constants import (
    RD_ALIGNED,
    RD_AXIS,
    RD_NORMAL,
    RD_PLANE_OFFSET,
    RD_PLANE_SCANNED,
    RD_POINT,
    RD_SELECTED_RING,
)
from cloudet.ui.errors import report_exception
from cloudet.ui.view_coords import to_view_point, to_view_points
from cloudet.ui.widgets import line_tube_mesh

PREVIEW_ACTORS = ("rd_preview_offset", "rd_preview_offset_e", "rd_preview_axis", "rd_preview_point",
                  "rd_preview_end0", "rd_preview_end1")
_SUFFIXES = ("", "_e", "_n", "_ring", "_cap0", "_cap1", "_tip")  # the actors of one entity
_QUAD = np.array([3, 0, 1, 2, 3, 0, 2, 3], dtype=np.int64)  # a plane patch's two triangles


def aligned_entity_ids(session) -> list[str]:
    """The FRAME triad's ids the session can show (in their fixed order)."""
    available = session.available_aligned_ids()
    return [eid for eid in ALIGNED_ENTITY_IDS if eid in available]


def actor_name(entity_id: str) -> str:
    """The 3D view's actor name of an entity (``rd_<id>``, unsafe characters replaced)."""
    return "rd_" + "".join(c if c.isalnum() or c in "-_" else "_" for c in entity_id)


class ReductionOverlays:
    """Draws the open scan's reduction session in the 3D view and remembers the actors it added."""

    def __init__(self, win):
        self.win = win
        self._names: list[str] = []

    # ------------------------------------------------------------------ what is drawn

    def overlay_ids(self) -> list[str]:
        """Every entity with an overlay: the session's, then the FRAME triad's."""
        return list(self.win.reduction.ids()) + aligned_entity_ids(self.win.reduction)

    def _visible(self, eid: str) -> bool:
        return self.win.reduction.visible.get(eid, True)

    def clear(self) -> None:
        for name in self._names:
            self.win.plotter.remove_actor(name, render=False)
        self._names = []

    def redraw_all(self, selected: set[str]) -> None:
        """Every visible entity and the labels (not rendered)."""
        self.clear()
        for eid in self.overlay_ids():
            if self._visible(eid):
                self._add(eid, selected=eid in selected)
        self._refresh_labels()

    def redraw(self, eids: list[str], selected: set[str], *, render: bool = True) -> None:
        """Rebuild the overlays of ``eids`` only; leave the rest in place."""
        if eids:
            ids = set(self.overlay_ids())
            for eid in eids:
                self._remove(eid)
                if eid in ids and self._visible(eid):
                    self._add(eid, selected=eid in selected)
            self._refresh_labels()
        if render:
            self.win.plotter.render()

    def set_visible(self, eid: str, visible: bool, selected: set[str]) -> None:
        """Show or hide one entity's overlay without rebuilding the rest."""
        names = self._entity_names(eid)
        if visible and not names:
            self._add(eid, selected=eid in selected)
        else:
            actors = self.win.plotter.actors
            for n in names:
                if (actor := actors.get(n)) is not None:
                    actor.SetVisibility(1 if visible else 0)
        self._refresh_labels()
        self.win.plotter.render()

    def _entity_names(self, eid: str) -> list[str]:
        base = actor_name(eid)
        want = {base + s for s in _SUFFIXES}
        return [n for n in self._names if n in want]

    def _remove(self, eid: str) -> None:
        names = set(self._entity_names(eid))
        for n in names:
            self.win.plotter.remove_actor(n, render=False)
        self._names = [n for n in self._names if n not in names]

    def _mesh(self, mesh, name: str, **kw) -> None:
        self.win.plotter.add_mesh(mesh, name=name, reset_camera=False, pickable=False, render=False, **kw)
        self._names.append(name)

    # ------------------------------------------------------------------ one entity

    def _add(self, eid: str, *, selected: bool) -> None:
        try:
            if is_aligned_axis_id(eid):
                self._add_aligned_axis(eid, selected)
            elif is_aligned_plane_id(eid):
                self._add_aligned_plane(eid, selected)
            elif is_aligned_id(eid):
                self._add_aligned_origin(eid, selected)
            else:
                kind = self.win.reduction.kind_of(eid)
                {"plane": self._add_plane, "line": self._add_line, "point": self._add_point}[kind](eid, selected)
        except Exception as e:
            report_exception(e, "aligned overlay" if is_aligned_id(eid) else "reduction overlay")

    def _patch(self, name: str, corners: np.ndarray, color: str, *, opacity: float, selected: bool) -> None:
        mesh = pv.PolyData(corners, faces=_QUAD)
        self._mesh(mesh, name, color=color, opacity=opacity)
        self._mesh(mesh, name + "_e", style="wireframe", color=RD_SELECTED_RING if selected else color,
                   line_width=4 if selected else 2)

    def _add_plane(self, eid: str, selected: bool) -> None:
        r = self.win.reduction
        plane, size = r.plane(eid), r.overlay_mm(eid)
        corners_s = plane_patch_corners(plane, center=r.anchors.get(eid), size_mm=size)
        corners = to_view_points(self.win.view_frame, corners_s)
        color = RD_PLANE_SCANNED if r.record_of(eid).get("provenance") == "scanned" else RD_PLANE_OFFSET
        name = actor_name(eid)
        self._patch(name, corners, color, opacity=0.55 if selected else 0.35, selected=selected)
        tip = to_view_point(self.win.view_frame, corners_s.mean(axis=0) + plane.normal * (size * 0.2))
        self._mesh(pv.Line(corners.mean(axis=0), tip), name + "_n", color="#ffffff" if selected else RD_NORMAL,
                   line_width=3 if selected else 2)

    def _add_line(self, eid: str, selected: bool) -> None:
        r = self.win.reduction
        seg = line_segment_points(r.line(eid), half_length_mm=r.overlay_mm(eid), center=r.anchors.get(eid))
        seg = to_view_points(self.win.view_frame, seg)
        width = r.overlay_width_mm(eid)
        name = actor_name(eid)
        self._mesh(line_tube_mesh(seg[0], seg[1], width * (1.25 if selected else 1.0)), name, color=RD_AXIS)
        if selected:
            for i, pt in enumerate(seg):
                self._mesh(pv.Sphere(radius=max(0.8 * width, 0.4), center=pt.tolist()), f"{name}_cap{i}",
                           color=RD_SELECTED_RING)

    def _ball(self, name: str, centre: np.ndarray, radius: float, color: str, selected: bool) -> None:
        self._mesh(pv.Sphere(radius=radius, center=centre.tolist()), name, color=color)
        if selected:
            self._mesh(pv.Sphere(radius=radius * 1.35, center=centre.tolist()), name + "_ring", style="wireframe",
                       color=RD_SELECTED_RING, line_width=2)

    def _add_point(self, eid: str, selected: bool) -> None:
        r = self.win.reduction
        centre = to_view_point(self.win.view_frame, r.point(eid))
        self._ball(actor_name(eid), centre, r.overlay_mm(eid) * (1.4 if selected else 1.0), RD_POINT, selected)

    def _add_aligned_axis(self, eid: str, selected: bool) -> None:
        """An RGB arrow from the FRAME origin along the view's +X / +Y / +Z."""
        r = self.win.reduction
        origin, tip = axis_arrow_points(r.line(eid), max(r.overlay_mm(eid), 1.0))
        origin_v, tip_v = to_view_point(self.win.view_frame, origin), to_view_point(self.win.view_frame, tip)
        d = tip_v - origin_v
        n = float(np.linalg.norm(d))
        if n < 1e-9:
            return
        d = d / n
        tip_len = min(max(0.16 * n, 8.0), 0.4 * n)
        width = r.overlay_width_mm(eid) * (1.35 if selected else 1.0)
        color = RD_ALIGNED.get(eid, RD_AXIS)
        name = actor_name(eid)
        self._mesh(line_tube_mesh(origin_v, tip_v - tip_len * d, width), name, color=color)
        cone = pv.Cone(center=(tip_v - 0.5 * tip_len * d).tolist(), direction=d.tolist(), height=float(tip_len),
                       radius=max(1.1 * width, 0.4), resolution=16)
        self._mesh(cone, name + "_tip", color=color)
        if selected:
            self._mesh(pv.Sphere(radius=max(0.7 * width, 0.5), center=tip_v.tolist()), name + "_cap0",
                       color=RD_SELECTED_RING)

    def _add_aligned_origin(self, eid: str, selected: bool) -> None:
        r = self.win.reduction
        centre = to_view_point(self.win.view_frame, r.point(eid))
        radius = max(r.overlay_mm(eid), 6.0) * (1.4 if selected else 1.0)
        self._ball(actor_name(eid), centre, radius, RD_ALIGNED.get(eid, RD_POINT), selected)

    def _add_aligned_plane(self, eid: str, selected: bool) -> None:
        r = self.win.reduction
        corners = plane_patch_corners(r.plane(eid), center=r.point(ALIGNED_ORIGIN_ID),
                                      size_mm=max(r.overlay_mm(eid), 1.0))
        self._patch(actor_name(eid), to_view_points(self.win.view_frame, corners),
                    RD_ALIGNED.get(eid, RD_PLANE_OFFSET), opacity=0.40 if selected else 0.22, selected=selected)

    # ------------------------------------------------------------------ labels

    def _label_position(self, eid: str) -> np.ndarray:
        r = self.win.reduction
        if is_aligned_axis_id(eid):
            return axis_arrow_points(r.line(eid), r.overlay_mm(eid))[1]
        if is_aligned_origin_id(eid):
            return r.point(eid)
        size = r.overlay_mm(eid)
        if is_aligned_plane_id(eid):
            return r.point(ALIGNED_ORIGIN_ID) + r.plane(eid).normal * (size * 0.08)
        kind, anchor = r.kind_of(eid), r.anchors.get(eid)
        if kind == "plane":
            plane = r.plane(eid)
            centre = anchor if anchor is not None else -plane.d * plane.normal
            centre = centre - plane.signed_distances(centre.reshape(1, 3))[0] * plane.normal
            return centre + plane.normal * (size * 0.08)
        if kind == "line":
            seg = line_segment_points(r.line(eid), half_length_mm=size, center=anchor)
            return 0.5 * (seg[0] + seg[1])
        return r.point(eid)

    def _refresh_labels(self) -> None:
        self.win.plotter.remove_actor("rd_labels", render=False)
        self._names = [n for n in self._names if n != "rd_labels"]
        pts, text = [], []
        for eid in self.overlay_ids():
            if not self._visible(eid):
                continue
            try:
                pts.append(self._label_position(eid))
                text.append(ALIGNED_LABELS.get(eid, eid))
            except Exception as e:
                report_exception(e, "reduction label")
        if pts:
            self.win.plotter.add_point_labels(
                to_view_points(self.win.view_frame, np.stack(pts, axis=0)), text, name="rd_labels", font_size=14,
                point_size=0, shape_opacity=0.75, fill_shape=True, reset_camera=False, pickable=False, render=False)
            self._names.append("rd_labels")

    # ------------------------------------------------------------------ the preview of a step

    def clear_preview(self) -> None:
        for name in PREVIEW_ACTORS:
            self.win.plotter.remove_actor(name, render=False)

    def _preview_mesh(self, mesh, name: str, **kw) -> None:  # not remembered: clear_preview removes it
        self.win.plotter.add_mesh(mesh, name=name, reset_camera=False, pickable=False, render=False, **kw)

    def draw_preview(self, preview) -> None:
        """The entity a step would make, in green (not rendered)."""
        vf, defaults = self.win.view_frame, self.win.reduction.display_default_mm
        if preview.kind == "plane" and preview.plane is not None:
            corners = plane_patch_corners(preview.plane, center=preview.anchor, size_mm=preview.overlay_mm)
            mesh = pv.PolyData(to_view_points(vf, corners), faces=_QUAD)
            self._preview_mesh(mesh, "rd_preview_offset", color="#2ecc71", opacity=0.45)
            self._preview_mesh(mesh, "rd_preview_offset_e", style="wireframe", color="#27ae60", line_width=2)
        elif preview.kind == "line" and preview.line is not None:
            centre = preview.anchor if preview.anchor is not None else preview.line.point
            seg = to_view_points(vf, line_segment_points(preview.line, half_length_mm=float(preview.overlay_mm),
                                                         center=centre))
            self._preview_mesh(line_tube_mesh(seg[0], seg[1], preview.overlay_width_mm), "rd_preview_axis",
                               color="#2ecc71")
        elif preview.kind == "point" and preview.point is not None:
            radius = max(float(defaults.get("point", 4.0)), 0.5)
            if preview.segment_ends is not None:
                end_a, end_b = preview.segment_ends
                width = float(preview.overlay_width_mm or defaults.get("line_diameter", 1.0))
                self._preview_mesh(line_tube_mesh(to_view_point(vf, end_a), to_view_point(vf, end_b), width),
                                   "rd_preview_axis", color="#2ecc71")
                for i, pt in enumerate((end_a, end_b)):
                    self._preview_mesh(pv.Sphere(radius=radius, center=to_view_point(vf, pt).tolist()),
                                       f"rd_preview_end{i}", color="#27ae60")
            self._preview_mesh(pv.Sphere(radius=radius * 1.4, center=to_view_point(vf, preview.point).tolist()),
                               "rd_preview_point", color="#2ecc71")
