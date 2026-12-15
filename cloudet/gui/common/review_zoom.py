"""Draw the height-magnified 3D scene of a measured surface."""

import numpy as np
import pyvista as pv
from PySide6.QtWidgets import QVBoxLayout, QWidget

from cloudet.gui.common.render_surface import mount_render_view
from cloudet.core.surface_sections import REVIEW_SHOWN_POINTS, plane_step_um, thin

ZOOM_ELEVATION = (0.0, 30.0)  # Camera tilt limits above the local face (degrees).
ZOOM_START_ELEVATION = 12.0  # Initial camera tilt above the local face (degrees).
DEFAULT_HEIGHT_STEP_UM = 100.0  # Reference plane spacing before any scan heights are available.
HEIGHT_QUANTILES = (0.002, 0.998)  # Bounds used for camera fitting without distant height outliers.
GRID_LEVEL_LIMIT = 50  # Maximum number of reference planes on either side of zero.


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
        camera = self.zoom.camera
        focus = np.asarray(camera.focal_point, dtype=np.float64)
        offset = np.asarray(camera.position, dtype=np.float64) - focus
        distance = float(np.linalg.norm(offset))
        if distance == 0:
            return
        horizontal_distance = np.hypot(offset[0], offset[1])
        azimuth = (np.arctan2(offset[1], offset[0]) if horizontal_distance > 1e-12 * distance
                   else np.arctan2(*camera.up[1::-1]) + np.pi)
        elevation = np.degrees(np.arctan2(offset[2], horizontal_distance))
        elevation = float(np.radians(np.clip(elevation, *ZOOM_ELEVATION)))
        direction = np.array([np.cos(elevation) * np.cos(azimuth),
                              np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
        camera.position = tuple(focus + distance * direction)
        camera.up = (0.0, 0.0, 1.0)

    def plane_step(self) -> float:
        """Choose a round spacing that keeps reference planes apart on screen."""
        if self.data.plane_step_um:
            return float(self.data.plane_step_um)
        face = self.data.face
        heights = self._drawn_heights(self.data.zoom_sources())
        if face is None or heights is None:
            return DEFAULT_HEIGHT_STEP_UM
        low, high = heights * 1e3
        return plane_step_um(float(low), float(high), self.data.k, self._span(face))

    @staticmethod
    def _drawn_heights(sources):
        heights = [source.uvh_mm[:, 2] for source in sources]
        return np.quantile(np.concatenate(heights), HEIGHT_QUANTILES) if heights else None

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
        lower_u, upper_u = face.bins_i.min() * size, (face.bins_i.max() + 1) * size
        lower_v, upper_v = face.bins_j.min() * size, (face.bins_j.max() + 1) * size
        heights = self._drawn_heights(sources)
        lower_height, upper_height = (0.0, 0.0) if heights is None else heights
        if self.data.show_planes:
            self._draw_planes(face, step, float(lower_height) * 1e3, float(upper_height) * 1e3)
        self._place_sections()
        if not self._zoom_camera_set:
            centre = np.array([(lower_u + upper_u) / 2, (lower_v + upper_v) / 2, 0.0])
            elevation = np.radians(ZOOM_START_ELEVATION)
            direction = np.array([0.0, -np.cos(elevation), np.sin(elevation)])
            self.zoom.camera.focal_point = tuple(centre)
            self.zoom.camera.position = tuple(centre + max(upper_u - lower_u, upper_v - lower_v) * 2.0 * direction)
            self.zoom.camera.up = (0.0, 0.0, 1.0)
            self._zoom_camera_set = True
            self._zoom_refit = True
        if self._zoom_refit:
            scale = self.data.k
            self._fit_zoom((lower_u, upper_u, lower_v, upper_v,
                            min(lower_height * scale, 0.0), max(upper_height * scale, 0.0)))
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
        """Fit the projected bounding box while preserving the camera direction."""
        plotter = self.zoom
        camera = plotter.camera
        bounds_by_axis = np.asarray(bounds, dtype=np.float64).reshape(3, 2)
        centre = bounds_by_axis.mean(axis=1)
        direction = np.asarray(camera.position, dtype=np.float64) - np.asarray(camera.focal_point, dtype=np.float64)
        distance = float(np.linalg.norm(direction)) or 1.0
        direction /= distance
        right = np.cross(-direction, (0.0, 0.0, 1.0))
        right = right / (np.linalg.norm(right) or 1.0)
        up = np.cross(right, -direction)
        corners = np.array([[u, v, height] for u in bounds_by_axis[0]
                            for v in bounds_by_axis[1] for height in bounds_by_axis[2]]) - centre
        half_width = float(np.abs(corners @ right).max())
        half_height = float(np.abs(corners @ up).max())
        aspect = max(plotter.width(), 1) / max(plotter.height(), 1)
        face_span = float(np.ptp(bounds_by_axis[:2], axis=1).max())
        camera.focal_point = tuple(centre)
        camera.position = tuple(centre + direction * max(distance, 3.0 * face_span))
        camera.up = (0.0, 0.0, 1.0)
        # Reserve room for the height labels at the right edge.
        camera.parallel_scale = max(half_height * 1.06, half_width * 1.2 / aspect)
        plotter.renderer.ResetCameraClippingRange()

    def _draw_planes(self, face, step_um: float, lower_um: float, upper_um: float) -> None:
        """Draw and label parallel reference planes at regular heights."""
        plotter, scale, bin_mm = self.zoom, self.data.k, face.bin_mm
        levels = np.arange(np.floor(min(lower_um, 0.0) / step_um),
                           np.ceil(max(upper_um, 0.0) / step_um) + 1) * step_um
        levels = levels[np.abs(levels) <= GRID_LEVEL_LIMIT * step_um]
        base = _squares((face.bins_i + 0.5) * bin_mm, (face.bins_j + 0.5) * bin_mm,
                        np.zeros(len(face.bins_i)), bin_mm)
        lower_u, upper_u = face.bins_i.min() * bin_mm, (face.bins_i.max() + 1) * bin_mm
        lower_v, upper_v = face.bins_j.min() * bin_mm, (face.bins_j.max() + 1) * bin_mm
        rim_points = [[lower_u, lower_v, 0], [upper_u, lower_v, 0], [upper_u, upper_v, 0], [lower_u, upper_v, 0]]
        rim = pv.PolyData(np.array(rim_points, dtype=np.float64))
        rim.lines = np.array([5, 0, 1, 2, 3, 0])
        corner = (float(upper_u), float(lower_v))
        label_positions, labels = [], []
        for level in levels:
            display_height = level * 1e-3 * scale
            plane = base.copy()
            plane.points[:, 2] = display_height
            zero = abs(level) < 1e-9
            plotter.add_mesh(plane, color="#4a6fa5" if not zero else "#222222", opacity=0.12 if zero else 0.04,
                             show_edges=False, lighting=False, name=f"plane_{level:g}", pickable=False, render=False)
            outline = rim.copy()
            outline.points[:, 2] = display_height
            plotter.add_mesh(outline, color="#222222" if zero else "#4a6fa5", opacity=0.9 if zero else 0.55,
                             line_width=2 if zero else 1, lighting=False, name=f"rim_{level:g}", pickable=False,
                             render=False)
            label_positions.append((*corner, display_height))
            labels.append(f"{level:+g} µm" if not zero else "0 (P)")
        if label_positions:
            plotter.add_point_labels(label_positions, labels, font_size=10, shape=None, show_points=False,
                                     name="plane_labels", always_visible=True, text_color="#334466", render=False)

def _squares(u, v, h, size):
    s = size / 2.0
    n = len(u)
    corners = np.stack([np.c_[u - s, v - s, h], np.c_[u + s, v - s, h], np.c_[u + s, v + s, h], np.c_[u - s, v + s, h]],
                       axis=1).reshape(-1, 3)
    faces = np.hstack([np.full((n, 1), 4), np.arange(4 * n).reshape(n, 4)]).ravel()
    return pv.PolyData(corners, faces)
