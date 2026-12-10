"""Show the open Mark scan's stickers and cone observations."""

import numpy as np
import pyvista as pv

from cloudet.data.layout import PHASE_REGISTER
from cloudet.data.markers import load_markers
from cloudet.data.schema import circle_from_json
from cloudet.gui.common.coordinates import to_view_points
from cloudet.gui.mark.state import frame_key

# Marks use the open scan's colour.
OPEN_SCAN_COLOUR = "#d1d1d1"


def _rings(circles: list[dict], n: int = 64):
    """Polylines of circle rims and their centers / names, from saved circle JSON."""
    pts, lines, centers, names = [], [], [], []
    for c in circles:
        try:
            cir = circle_from_json(c)
        except (KeyError, TypeError, ValueError):
            continue
        nrm = np.asarray(cir.normal, dtype=np.float64)
        nrm = nrm / max(float(np.linalg.norm(nrm)), 1e-12)
        tmp = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(nrm, tmp)
        u /= np.linalg.norm(u)
        v = np.cross(nrm, u)
        t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        ring = np.asarray(cir.center) + 0.5 * float(cir.diameter_mm) * (
            np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
        )
        k = sum(len(p) for p in pts)
        pts.append(ring)
        lines.extend([n + 1, *range(k, k + n), k])
        centers.append(np.asarray(cir.center, dtype=np.float64))
        names.append(str(c.get("name") or f"cir{int(c.get('circle_index', 0))}"))
    if not pts:
        return None, None, None, []
    return np.vstack(pts), np.asarray(lines, dtype=np.int64), np.vstack(centers), names


def _cone_axes(centers: np.ndarray, half_mm: float = 6.0):
    """Axis-aligned cross hairs at each cone centre (mm)."""
    if len(centers) == 0:
        return None, None
    arms = np.array(
        [
            [-half_mm, 0.0, 0.0],
            [half_mm, 0.0, 0.0],
            [0.0, -half_mm, 0.0],
            [0.0, half_mm, 0.0],
            [0.0, 0.0, -half_mm],
            [0.0, 0.0, half_mm],
        ],
        dtype=np.float64,
    )
    pts, lines = [], []
    for c in centers:
        k = len(pts)
        for a in arms:
            pts.append(c + a)
        # three segments: x, y, z
        lines.extend([2, k + 0, k + 1, 2, k + 2, k + 3, 2, k + 4, k + 5])
    return np.asarray(pts, dtype=np.float64), np.asarray(lines, dtype=np.int64)


class ScanMarkers:
    """Style and refresh the observations of the scan on display."""

    def _ms_sticker_circles(self, sid: str) -> list:
        """Sticker / circular-feature rings for 3D markers (Register only)."""
        return [c for g in self.win.model.summaries(sid, phase=PHASE_REGISTER) for c in g.entities("circle")]

    def _ms_reload_marker_set(self) -> None:
        """Read markers.json: the window's one read of it. A file that cannot be read (malformed,
        or an older version with stickers: ``cloudet migrate``) is said once and leaves the
        markers empty; the project still opens and the queries never raise."""
        self._ms_marker_set, self._ms_marker_error = None, None
        try:
            self._ms_marker_set = load_markers(self.win.project_root)
        except ValueError as e:
            self._ms_marker_error = str(e)
            self.win.status(f"error: markers.json cannot be read: {e}")

    def _ms_cone_observations(self, sid: str) -> list:
        """Cone (contact) marker observations for ``sid`` from markers.json."""
        if self._ms_marker_set is None and self._ms_marker_error is None:
            self._ms_reload_marker_set()
        ms = self._ms_marker_set
        if ms is None:
            return []
        return [o for o in ms.observations if o.scan == sid and o.kind == "cone"]

    def ms_marker_count(self, sid: str) -> int:
        """Register: stickers in groups + cones in markers.json. Measure: groups."""
        summaries = self.win.model.summaries(sid)
        n_stickers = sum(len(g.entities("circle")) for g in summaries)
        return n_stickers + len(self._ms_cone_observations(sid))

    def ms_on_transforms_changed(self) -> None:
        """Refresh observation rows after loading a new registration."""
        self._markers_fill()

    def sync_overlays(self) -> None:
        """Redraw the open scan's markers when their size or frame changes."""
        signature = self.win.open_scan, frame_key(self.win.view_frame), self.win.settings.view.active_point_size
        if getattr(self, "_marker_view_inputs", None) != signature:
            self._ms_draw_overlays(render=False)

    def _ms_draw_overlays(self, *, render: bool = True, clouds: bool = True) -> None:
        """Draw the open scan's stickers and cones over its cloud."""
        if self.win.plotter is None:
            return
        for name in self._ms_overlay_actors:
            self.win.plotter.remove_actor(name, render=False)
        self._ms_overlay_actors = []
        scan = self.win.open_scan
        if scan is not None:
            self._ms_draw_scan_markers(scan)
        self._marker_view_inputs = scan, frame_key(self.win.view_frame), self.win.settings.view.active_point_size
        if render:
            self.win.plotter.render()

    def _ms_draw_scan_markers(self, sid: str) -> None:
        """Draw sticker rims, cone crosses and their names."""
        color = OPEN_SCAN_COLOUR
        view = self.win.settings.view

        def place(xyz):
            return to_view_points(self.win.view_frame, xyz)

        def add(kind, mesh, **kw):
            name = f"ms_overlay_{kind}_{sid}"
            if kind == "cone_pt":
                self.win.plotter.add_points(mesh, name=name, reset_camera=False, pickable=False, **kw)
            else:
                self.win.plotter.add_mesh(mesh, name=name, reset_camera=False, pickable=False, **kw)
            self._ms_overlay_actors.append(name)

        label_pts: list[np.ndarray] = []
        label_txt: list[str] = []
        pts, lines, centers, labels = _rings(self._ms_sticker_circles(sid))
        if pts is not None:
            ring = pv.PolyData(place(pts))
            ring.lines = lines
            add("cir", ring, color=color, line_width=2.0)
            label_pts += list(centers)
            label_txt += [f"{sid}:{lab}" for lab in labels]
        cones = self._ms_cone_observations(sid)
        if cones:
            cxyz = np.asarray([o.xyz for o in cones], dtype=np.float64)
            cross_pts, cross_lines = _cone_axes(cxyz)
            if cross_pts is not None:
                cross = pv.PolyData(place(cross_pts))
                cross.lines = cross_lines
                add("cone", cross, color=color, line_width=2.5)
            add("cone_pt", place(cxyz), color=color, point_size=max(10.0, float(view.active_point_size) * 2.0),
                render_points_as_spheres=True)
            label_pts += [np.asarray(o.xyz, dtype=np.float64) for o in cones]
            label_txt += [f"{sid}:{o.marker}" for o in cones]
        if label_pts:
            name = f"ms_overlay_lbl_{sid}"
            self.win.plotter.add_point_labels(  # black on light clouds; the scan's tint is for rings and points
                place(np.vstack(label_pts)), label_txt, name=name, font_size=11, text_color="black",
                show_points=False, shape=None, always_visible=True, reset_camera=False)
            self._ms_overlay_actors.append(name)
