"""Prepare the open scan's sticker rims and cone observations."""

import numpy as np
import pyvista as pv

from cloudet.data.schema import circle_from_json
from cloudet.gui.common.scene_content import CloudMark, MeshMark, PickTarget, ScreenLabels, sticker_symbol
from cloudet.gui.mark.entity_labels import circle_label
from cloudet.gui.project_selection import CircleKey
from cloudet.mark.stickers import is_marker_circle

# Marks use the open scan's colour.
OPEN_SCAN_COLOUR = "#d1d1d1"


def _rings(circles: list[tuple[int, dict]], samples: int = 64):
    """Build rim polylines, fitted-feature labels, and sticker selection anchors."""
    rim_points, lines, centers, names, stickers = [], [], [], [], []
    for plane_id, entry in circles:
        try:
            circle = circle_from_json(entry)
        except (KeyError, TypeError, ValueError):
            continue
        normal = np.asarray(circle.normal, dtype=np.float64)
        normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
        reference_axis = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(normal, reference_axis)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        angles = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
        ring = np.asarray(circle.center) + 0.5 * float(circle.diameter_mm) * (
            np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v
        )
        first_vertex = sum(len(rim) for rim in rim_points)
        rim_points.append(ring)
        lines.extend([samples + 1, *range(first_vertex, first_vertex + samples), first_vertex])
        centre = np.asarray(circle.center, dtype=np.float64)
        name = circle_label(entry)
        if is_marker_circle(entry):
            key = plane_id, int(entry.get("circle_index", 0))
            stickers.append((key, centre, name))
        else:
            centers.append(centre)
            names.append(name)
    if not rim_points:
        return None, None, None, [], stickers
    return np.vstack(rim_points), np.asarray(lines, dtype=np.int64), centers, names, stickers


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
    endpoints, lines = [], []
    for centre in centers:
        first_vertex = len(endpoints)
        for arm in arms:
            endpoints.append(centre + arm)
        for start in range(first_vertex, first_vertex + len(arms), 2):
            lines.extend([2, start, start + 1])
    return np.asarray(endpoints, dtype=np.float64), np.asarray(lines, dtype=np.int64)


class ScanMarkers:
    """Style and refresh the observations of the scan on display."""

    def __init__(self, page):
        self.page = page
        self._geometry = ((), (), (), ())
        self._markers = None
        self.error = None
        self._marker_view_inputs = None

    def _sticker_circles(self, sid: str) -> list:
        """Return the fitted circular features and their plane identities."""
        summaries = self.page.window().project_state.mark.summaries(sid)
        return [(plane.id, circle) for plane in summaries for circle in plane.entities("circle")]

    def reload_observations(self) -> None:
        """Adopt the visible marker observations from the project's shared records."""
        window = self.page.window()
        self._markers = window.project_state.view.catalogue.markers
        self.error = window.files.marker_read_problem()

    def ensure_observations(self):
        """Use the saved revision the open project holds."""
        self.reload_observations()

    def _cone_observations(self, sid: str) -> list:
        """Cone (contact) marker observations for ``sid`` from markers.json."""
        self.ensure_observations()
        markers = self._markers
        if markers is None:
            return []
        return [observation for observation in markers.observations
                if observation.scan == sid and observation.kind == "cone"]

    def count(self, sid: str) -> int:
        """Count circles fitted to planes and cone observations of the scan."""
        summaries = self.page.window().project_state.mark.summaries(sid)
        circle_count = sum(len(plane.entities("circle")) for plane in summaries)
        return circle_count + len(self._cone_observations(sid))

    def observations_changed(self):
        """Rebuild the mark geometry when the observations or fits change."""
        self._marker_view_inputs = None
        self.page.state.view_inputs_changed()

    def scene_geometry(self):
        """Return the rims, contact marks and sticker centres in the scan's current frame."""
        scan = self.page.state.open_scan
        signature = scan, self.page.state.view_settings.active_point_size
        if self._marker_view_inputs != signature:
            self._geometry = self._scan_geometry(scan) if scan is not None else ((), (), (), ())
            self._marker_view_inputs = signature
        clouds, meshes, labels, stickers = self._geometry
        if not stickers:
            return clouds, meshes, labels, ()
        selected = set(self.page.window().project_state.selection.of_type(CircleKey))
        keys = ((CircleKey(scan, *key), position, name) for key, position, name in stickers)
        centres = tuple(sticker_symbol(key, position, name, selected=key in selected) for key, position, name in keys)
        return clouds, meshes, labels, centres

    @staticmethod
    def targets(centres):
        """Make the actual sticker centres selectable in front of their plane polygons."""
        return tuple(PickTarget(centre.key, np.asarray(centre.position).reshape(1, 3), tooltip=centre.label)
                     for centre in centres)

    def _scan_geometry(self, scan):
        colour = OPEN_SCAN_COLOUR
        style = self.page.state.view_settings
        clouds, meshes = [], []
        anchors, names = [], []

        points, lines, centers, labels, stickers = _rings(self._sticker_circles(scan))
        if points is not None:
            rim = pv.PolyData(points)
            rim.lines = lines
            meshes.append(MeshMark(("rims", scan), rim, colour, width=2.0))
            anchors.extend(centers)
            names.extend(f"{scan}:{label}" for label in labels)
        cones = self._cone_observations(scan)
        if cones:
            centers = np.asarray([observation.xyz for observation in cones], dtype=np.float64)
            points, lines = _cone_axes(centers)
            cross = pv.PolyData(points)
            cross.lines = lines
            meshes.append(MeshMark(("cones", scan), cross, colour, width=2.5))
            clouds.append(CloudMark(("cone centers", scan), centers, colour,
                                    max(10.0, float(style.active_point_size) * 2.0), spheres=True))
            anchors.extend(centers)
            names.extend(f"{scan}:{observation.marker}" for observation in cones)
        labels = (ScreenLabels(scan, tuple(np.vstack(anchors)), tuple(names)),) if anchors else ()
        return tuple(clouds), tuple(meshes), labels, stickers
