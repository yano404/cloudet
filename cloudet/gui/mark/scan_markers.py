"""Prepare the open scan's sticker rims and cone observations."""

import numpy as np
import pyvista as pv

from cloudet.data.layout import PHASE_REGISTER
from cloudet.data.markers import load_markers
from cloudet.data.schema import circle_from_json
from cloudet.gui.common.coordinates import to_view_points
from cloudet.gui.common.scene_content import CloudMark, MeshMark, ScreenLabels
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

    def __init__(self, window):
        self.win = window
        self._geometry = ((), (), ())
        self._markers = None
        self.error = None
        self._marker_view_inputs = None

    def _sticker_circles(self, sid: str) -> list:
        """Sticker / circular-feature rings for 3D markers (Register only)."""
        return [c for g in self.win.outer.project_state.mark.summaries(sid, phase=PHASE_REGISTER) for c in g.entities("circle")]

    def reload_observations(self) -> None:
        """Read markers.json: the window's one read of it. A file that cannot be read (malformed,
        or an older version with stickers: ``cloudet migrate``) is said once and leaves the
        markers empty; the project still opens and the queries never raise."""
        self._markers, self.error = None, None
        try:
            self._markers = load_markers(self.win.outer.project_root)
        except ValueError as e:
            self.error = str(e)
            self.win.outer.status(f"error: markers.json cannot be read: {e}", workspace="mark")

    def ensure_observations(self):
        """Read the observation file when no result is cached."""
        if self._markers is None and self.error is None:
            self.reload_observations()

    def _cone_observations(self, sid: str) -> list:
        """Cone (contact) marker observations for ``sid`` from markers.json."""
        self.ensure_observations()
        ms = self._markers
        if ms is None:
            return []
        return [o for o in ms.observations if o.scan == sid and o.kind == "cone"]

    def count(self, sid: str) -> int:
        """Register: stickers in groups + cones in markers.json. Measure: groups."""
        summaries = self.win.outer.project_state.mark.summaries(sid)
        n_stickers = sum(len(g.entities("circle")) for g in summaries)
        return n_stickers + len(self._cone_observations(sid))

    def observations_changed(self):
        """Rebuild the mark geometry when the observations or fits change."""
        self._marker_view_inputs = None
        self.win.state.view_inputs_changed()

    def scene_geometry(self):
        """Return the rims, contact marks and labels in the scan's current frame."""
        scan = self.win.state.open_scan
        signature = scan, frame_key(self.win.state.view_frame), self.win.state.settings.view.active_point_size
        if self._marker_view_inputs != signature:
            self._geometry = self._scan_geometry(scan) if scan is not None else ((), (), ())
            self._marker_view_inputs = signature
        return self._geometry

    def _scan_geometry(self, scan):
        colour = OPEN_SCAN_COLOUR
        style = self.win.state.settings.view
        clouds, meshes = [], []
        anchors, names = [], []

        def place(points):
            return to_view_points(self.win.state.view_frame, points)

        points, lines, centers, labels = _rings(self._sticker_circles(scan))
        if points is not None:
            rim = pv.PolyData(place(points))
            rim.lines = lines
            meshes.append(MeshMark(("rims", scan), rim, colour, width=2.0))
            anchors.extend(centers)
            names.extend(f"{scan}:{label}" for label in labels)
        cones = self._cone_observations(scan)
        if cones:
            centers = np.asarray([observation.xyz for observation in cones], dtype=np.float64)
            points, lines = _cone_axes(centers)
            cross = pv.PolyData(place(points))
            cross.lines = lines
            meshes.append(MeshMark(("cones", scan), cross, colour, width=2.5))
            clouds.append(CloudMark(("cone centers", scan), place(centers), colour,
                                    max(10.0, float(style.active_point_size) * 2.0), spheres=True))
            anchors.extend(centers)
            names.extend(f"{scan}:{observation.marker}" for observation in cones)
        labels = (ScreenLabels(scan, tuple(place(np.vstack(anchors))), tuple(names)),) if anchors else ()
        return tuple(clouds), tuple(meshes), labels
