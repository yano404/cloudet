"""Draw the height-magnified 3D scene of a measured surface."""

import numpy as np
import pyvista as pv
from PySide6.QtWidgets import QVBoxLayout, QWidget

from cloudet.gui.common.render_surface import mount_render_view
from cloudet.core.surface_sections import REVIEW_SHOWN_POINTS, plane_step_um, thin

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
        """Choose a round spacing that keeps reference planes apart on screen."""
        if self.data.plane_step_um:
            return float(self.data.plane_step_um)
        face = self.data.face
        heights = self._drawn_heights(self.data.zoom_sources())
        if face is None or heights is None:
            return 100.0
        low, high = heights * 1e3
        return plane_step_um(float(low), float(high), self.data.k, self._span(face))

    @staticmethod
    def _drawn_heights(sources):
        heights = [source.uvh_mm[:, 2] for source in sources]
        return np.quantile(np.concatenate(heights), [0.002, 0.998]) if heights else None

    @staticmethod
    def _span(face):
        return max(np.ptp(face.bins_i) + 1, np.ptp(face.bins_j) + 1) * face.bin_mm

    def draw(self) -> None:
        """Draw visible sources, their cell medians, and the reference heights."""
        plotter = self.zoom
        if plotter is None:
            return
        face = self.data.face
        sources = self.data.zoom_sources()
        step = self.plane_step() if face is not None else None
        key = (id(face), self.data.focus, tuple((id(source), self.colour(source.key)) for source in sources),
               self.data.k, self.data.show_bins, self.data.show_planes, step, self.point_size())
        if key == self._zoom_drawn:
            self.update_sections()
            return
        self._zoom_drawn = key
        plotter.clear()
        self._section_position = None
        if face is not None:
            self._draw_surface(face, sources, step)
        plotter.render()

    def _draw_surface(self, face, sources, step):
        counts = [self._draw_source(face, source) for source in sources]
        if counts:
            grid = f"\nheight grid every {step:g} µm" if self.data.show_planes else ""
            self.zoom.add_text("\n".join(counts) + grid, position="lower_left", font_size=8,
                               color="#444444", name="counts", render=False)
        size = face.bin_mm
        lo_u, hi_u = face.bins_i.min() * size, (face.bins_i.max() + 1) * size
        lo_v, hi_v = face.bins_j.min() * size, (face.bins_j.max() + 1) * size
        heights = self._drawn_heights(sources)
        lo_h, hi_h = (0.0, 0.0) if heights is None else heights
        if self.data.show_planes:
            self._draw_planes(face, step, float(lo_h) * 1e3, float(hi_h) * 1e3)
        self._place_sections()
        if not self._zoom_camera_set:
            centre = np.array([(lo_u + hi_u) / 2, (lo_v + hi_v) / 2, 0.0])
            elevation = np.radians(ZOOM_START_ELEVATION)
            direction = np.array([0.0, -np.cos(elevation), np.sin(elevation)])
            self.zoom.camera.focal_point = tuple(centre)
            self.zoom.camera.position = tuple(centre + max(hi_u - lo_u, hi_v - lo_v) * 2.0 * direction)
            self.zoom.camera.up = (0.0, 0.0, 1.0)
            self._zoom_camera_set = True
            self._zoom_refit = True
        if self._zoom_refit:
            scale = self.data.k
            self._fit_zoom((lo_u, hi_u, lo_v, hi_v, min(lo_h * scale, 0.0), max(hi_h * scale, 0.0)))
            self._zoom_refit = False

    def _draw_source(self, face, source):
        points, scale = source.uvh_mm, self.data.k
        indices = thin(len(points), REVIEW_SHOWN_POINTS, source.key)
        vertices = np.c_[points[indices, :2], points[indices, 2] * scale]
        focus = self.data.focus
        faint = focus is not None and source.key != focus
        colour = self.colour(source.key)
        self.zoom.add_points(vertices, color=colour, name=f"p_{source.key}", point_size=self._scan_point_size(source.key),
                             opacity=0.12 if faint else 1.0, render_points_as_spheres=False, lighting=False, render=False)
        if self.data.show_bins:
            occupied = np.isfinite(source.height_mm)
            if occupied.any():
                size = face.bin_mm
                centre_u = (face.bins_i[occupied] + 0.5) * size
                centre_v = (face.bins_j[occupied] + 0.5) * size
                cells = _squares(centre_u, centre_v, source.height_mm[occupied] * scale, size * 0.9)
                self.zoom.add_mesh(cells, color=colour, name=f"s_{source.key}", show_edges=False,
                                   lighting=False, opacity=0.5, render=False)
        chosen = f" of {len(points):,}" if len(indices) < len(points) else ""
        return f"{self.data.source_label(source.key)}: {len(indices):,}{chosen} {source.point_kind}"

    def _scan_point_size(self, scan):
        return self.point_size() + (2.0 if scan == self.data.focus else 1.0)

    def refresh_point_sizes(self, *, render):
        """Restyle already uploaded points, including those in hidden Review panes."""
        if self.zoom is None or self._zoom_drawn is None:
            return
        for source in self.data.zoom_sources():
            actor = self.zoom.actors.get(f"p_{source.key}")
            if actor is not None:
                actor.GetProperty().SetPointSize(self._scan_point_size(source.key))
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
