"""Draw the height-magnified 3D scene of an overlap face."""

import numpy as np
import pyvista as pv
from PySide6.QtWidgets import QVBoxLayout, QWidget

from cloudet.gui.common.render_surface import mount_render_view
from cloudet.register.constants import GAP_SHOWN_POINTS as SHOWN_POINTS
from cloudet.register.face_sections import plane_step_um, shown_points, thin

ZOOM_ELEVATION = (0.0, 30.0)  # Camera tilt limits above the local face (degrees).
ZOOM_START_ELEVATION = 12.0  # Initial camera tilt above the local face (degrees).


class ReviewZoom:
    """Own the local camera and render the selected cross sections."""

    def __init__(self, data, colour, point_size):
        self.data = data
        self.colour = colour
        self.point_size = point_size
        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        self.zoom = mount_render_view(self.widget, layout, self._configure_plotter, name="Review 3D")
        self._zoom_drawn = None
        self._section_position = None
        self._zoom_camera_set = False
        self._zoom_refit = False

    def close(self):
        """Release the canvas after removing it from scene updates."""
        plotter, self.zoom = self.zoom, None
        if plotter is not None:
            plotter.close()

    def reset_camera(self):
        """Reset the camera for a newly selected face."""
        self._zoom_camera_set = False

    def refit_scale(self):
        """Fit to the new height exaggeration, keeping the direction."""
        self._zoom_refit = True
        self.draw()

    def _configure_plotter(self, plotter) -> None:
        """Keep the face normal up and constrain the camera tilt."""
        plotter.setMinimumSize(200, 140)
        plotter.enable_parallel_projection()
        plotter.enable_terrain_style(mouse_wheel_zooms=True)
        style = plotter.iren.interactor.GetInteractorStyle()
        style.AddObserver("InteractionEvent", lambda *_: self._clamp_zoom_camera())

    def _clamp_zoom_camera(self) -> None:
        """Keep the normal (z) up on the screen and the look down within ZOOM_ELEVATION."""
        cam = self.zoom.camera
        f = np.asarray(cam.focal_point, dtype=np.float64)
        d = np.asarray(cam.position, dtype=np.float64) - f
        r = float(np.linalg.norm(d))
        if r == 0:
            return
        flat = np.hypot(d[0], d[1])
        az = np.arctan2(d[1], d[0]) if flat > 1e-12 * r else np.arctan2(*cam.up[1::-1]) + np.pi
        el = np.degrees(np.arctan2(d[2], flat))
        lo, hi = ZOOM_ELEVATION
        el = float(np.radians(np.clip(el, lo, hi)))
        cam.position = tuple(f + r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]))
        cam.up = (0.0, 0.0, 1.0)

    def plane_step(self) -> float:
        """The reference planes' spacing (µm): the one chosen, else a round value that puts about six
        planes over the heights drawn and keeps them apart on the screen."""

        if self.data.plane_step_um:
            return float(self.data.plane_step_um)
        f = self.data.face
        hz = [p[:, 2] for p in (shown_points(f, g)[0] for g in self.data.zoom_gaps()) if len(p)] if f is not None else []
        if f is None or not hz:
            return 100.0
        lo, hi = np.quantile(np.concatenate(hz), [0.002, 0.998]) * 1e3
        b = f.bin_mm
        span = max((f.bins_i.max() - f.bins_i.min() + 1) * b, (f.bins_j.max() - f.bins_j.min() + 1) * b)
        return plane_step_um(float(lo), float(hi), self.data.k, span)

    def draw(self) -> None:
        """The zoomed points: S's points and the compared scan's (every seeing scan's with "all") at
        (u, v, k × h) in their colours (at most SHOWN_POINTS per scan; the counts are written); planes
        parallel to P at round heights, labelled; the cross at height 0; optionally each bin's median."""


        z = self.zoom
        if z is None:
            return
        f = self.data.face
        drawn = self.data.zoom_gaps()
        step = self.plane_step() if f is not None else None
        key = (id(f), self.data.focus, tuple((id(g), self.colour(g.scan)) for g in drawn), self.data.k,
               self.data.show_bins, self.data.show_planes, step, self.point_size())
        if key == self._zoom_drawn:
            self.update_sections()
            return
        self._zoom_drawn = key
        z.clear()
        self._section_position = None
        if f is None:
            z.render()
            return
        b, k = f.bin_mm, self.data.k
        counts = []
        shown = {g.scan: shown_points(f, g) for g in drawn}
        for g in drawn:
            pts, what = shown[g.scan]
            if not len(pts):
                continue
            q = thin(len(pts), SHOWN_POINTS, g.scan)
            P = np.c_[pts[q, 0], pts[q, 1], pts[q, 2] * k]
            faint = self.data.focus is not None and g.scan != self.data.focus
            z.add_points(P, color=self.colour(g.scan), name=f"p_{g.scan}", point_size=self._scan_point_size(g.scan),
                         opacity=0.12 if faint else 1.0, render_points_as_spheres=False, lighting=False, render=False)
            chosen = f" of {len(pts):,}" if len(q) < len(pts) else ""
            kind = " points" if self.data.legend else (" pick points" if what == "pick" else " band points")
            counts.append(f"{self.data.source_label(g.scan)}: {len(q):,}{chosen}{kind}")
            if self.data.show_bins:
                m = np.isfinite(g.h)
                if m.any():
                    cu, cv = (f.bins_i[m] + 0.5) * b, (f.bins_j[m] + 0.5) * b
                    z.add_mesh(_squares(cu, cv, g.h[m] * k, b * 0.9), color=self.colour(g.scan), name=f"s_{g.scan}",
                               show_edges=False, lighting=False, opacity=0.5, render=False)
        if counts:
            z.add_text("\n".join(counts) + (f"\nheight grid every {step:g} µm" if self.data.show_planes else ""),
                       position="lower_left", font_size=8, color="#444444", name="counts", render=False)
        lo_u, hi_u = f.bins_i.min() * b, (f.bins_i.max() + 1) * b
        lo_v, hi_v = f.bins_j.min() * b, (f.bins_j.max() + 1) * b
        hz = [pts[:, 2] for pts, _what in shown.values() if len(pts)]
        lo_h, hi_h = (np.quantile(np.concatenate(hz), [0.002, 0.998])) if hz else (0.0, 0.0)
        if self.data.show_planes:
            self._draw_planes(f, step, float(lo_h) * 1e3, float(hi_h) * 1e3)
        self._place_sections()
        span = max(hi_u - lo_u, hi_v - lo_v)
        if not self._zoom_camera_set:  # from the pick's lower edge (u right as at the pick), looking down a little
            c = np.array([(lo_u + hi_u) / 2, (lo_v + hi_v) / 2, 0.0])
            el = np.radians(ZOOM_START_ELEVATION)
            z.camera.focal_point = tuple(c)
            z.camera.position = tuple(c + span * 2.0 * np.array([0.0, -np.cos(el), np.sin(el)]))
            z.camera.up = (0.0, 0.0, 1.0)
            self._zoom_camera_set = True
            self._zoom_refit = True
        if self._zoom_refit:  # fit the face and most heights (a few stray points do not count)
            self._fit_zoom((lo_u, hi_u, lo_v, hi_v, min(lo_h * k, 0.0), max(hi_h * k, 0.0)))
            self._zoom_refit = False
        z.render()

    def _scan_point_size(self, scan):
        return self.point_size() + (2.0 if scan == self.data.focus else 1.0)

    def refresh_point_sizes(self, *, render):
        """Restyle already uploaded points, including those in hidden Review panes."""
        if self.zoom is None or self._zoom_drawn is None:
            return
        for gap in self.data.zoom_gaps():
            actor = self.zoom.actors.get(f"p_{gap.scan}")
            if actor is not None:
                actor.GetProperty().SetPointSize(self._scan_point_size(gap.scan))
        self._zoom_drawn = (*self._zoom_drawn[:-1], self.point_size())
        if render:
            self.zoom.render()

    def update_sections(self):
        """Move the height-zero cross without re-uploading the displayed scan points."""
        if self.zoom is not None and self.data.face is not None and self._place_sections():
            self.zoom.render()

    def _place_sections(self):
        position = self.data.cross_u, self.data.cross_v
        if position == self._section_position:
            return False
        for along in ("u", "v"):
            start, end = self.data.line_ends(along)
            line = pv.Line((*start, 0.0), (*end, 0.0))
            name = f"line_{along}"
            actor = self.zoom.actors.get(name)
            if actor is None:
                self.zoom.add_mesh(line, color="black", line_width=3, name=name, render=False)
            else:
                actor.GetMapper().SetInputData(line)
        self._section_position = position
        return True

    def _fit_zoom(self, bounds) -> None:
        """Fill the zoomed view with the box (parallel projection), the direction kept: its corners
        projected on the screen's axes give the scale."""
        z = self.zoom
        cam = z.camera
        b = np.asarray(bounds, dtype=np.float64).reshape(3, 2)
        c = b.mean(axis=1)
        d = np.asarray(cam.position, dtype=np.float64) - np.asarray(cam.focal_point, dtype=np.float64)
        dist = float(np.linalg.norm(d)) or 1.0
        d /= dist
        right = np.cross(-d, (0.0, 0.0, 1.0))
        right = right / (np.linalg.norm(right) or 1.0)
        up = np.cross(right, -d)
        corners = np.array([[x, y, w] for x in b[0] for y in b[1] for w in b[2]]) - c
        hw = float(np.abs(corners @ right).max())
        hh = float(np.abs(corners @ up).max())
        aspect = max(z.width(), 1) / max(z.height(), 1)
        span = float(np.ptp(b[:2], axis=1).max())
        cam.focal_point = tuple(c)
        cam.position = tuple(c + d * max(dist, 3.0 * span))
        cam.up = (0.0, 0.0, 1.0)
        cam.parallel_scale = max(hh * 1.06, hw * 1.2 / aspect)  # room for the planes' labels at the right
        z.renderer.ResetCameraClippingRange()

    def _draw_planes(self, f, step_um: float, lo_um: float, hi_um: float) -> None:
        """Planes parallel to P every ``step_um`` over the heights drawn (and 0), the shape of the face's
        range, translucent (0 darker), each labelled at its right front corner."""

        z, k, b = self.zoom, self.data.k, f.bin_mm
        levels = np.arange(np.floor(min(lo_um, 0.0) / step_um), np.ceil(max(hi_um, 0.0) / step_um) + 1) * step_um
        levels = levels[np.abs(levels) <= 50 * step_um]  # no more than a hundred
        base = _squares((f.bins_i + 0.5) * b, (f.bins_j + 0.5) * b, np.zeros(len(f.bins_i)), b)
        u0, u1 = f.bins_i.min() * b, (f.bins_i.max() + 1) * b  # each plane's edge: a crisp line at its height
        v0, v1 = f.bins_j.min() * b, (f.bins_j.max() + 1) * b
        rim = pv.PolyData(np.array([[u0, v0, 0], [u1, v0, 0], [u1, v1, 0], [u0, v1, 0]], dtype=np.float64))
        rim.lines = np.array([5, 0, 1, 2, 3, 0])
        corner = (float((f.bins_i.max() + 1) * b), float(f.bins_j.min() * b))
        pts, labels = [], []
        for lev in levels:
            m = base.copy()
            m.points[:, 2] = lev * 1e-3 * k
            zero = abs(lev) < 1e-9
            z.add_mesh(m, color="#4a6fa5" if not zero else "#222222", opacity=0.12 if zero else 0.04,
                       show_edges=False, lighting=False, name=f"plane_{lev:g}", pickable=False, render=False)
            r = rim.copy()
            r.points[:, 2] = lev * 1e-3 * k
            z.add_mesh(r, color="#222222" if zero else "#4a6fa5", opacity=0.9 if zero else 0.55,
                       line_width=2 if zero else 1, lighting=False, name=f"rim_{lev:g}", pickable=False, render=False)
            pts.append((corner[0], corner[1], lev * 1e-3 * k))
            labels.append(f"{lev:+g} µm" if not zero else "0 (P)")
        if pts:
            z.add_point_labels(pts, labels, font_size=10, shape=None, show_points=False, name="plane_labels",
                               always_visible=True, text_color="#334466", render=False)

def _squares(u, v, h, size):
    s = size / 2.0
    n = len(u)
    corners = np.stack([np.c_[u - s, v - s, h], np.c_[u + s, v - s, h], np.c_[u + s, v + s, h], np.c_[u - s, v + s, h]],
                       axis=1).reshape(-1, 3)
    faces = np.hstack([np.full((n, 1), 4), np.arange(4 * n).reshape(n, 4)]).ravel()
    return pv.PolyData(corners, faces)
