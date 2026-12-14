"""Open a fitted face in the production Mark workspace for a test."""

from dataclasses import dataclass

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QDialog, QTableView

from cloudet.gui.window import ProjectWindow
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.settings import CloudetSettings, RegistrationParams, save_settings

from tests.support.window_actions import button, drag, tree_row, wait_for_result


RADIUS_MM = 10.16
STICKERS = ((-25., -20., 0.31), (25., 18., 0.30))


def fitted_face(qtbot, host, circles=()):
    plane = {"normal": [1., 0., 0.], "d": -1000., "mad_sigma_mm": 0.01,
             "threshold_mm": 0.5, "status": "ok", "n_points": 1600}
    gid = host.window().project_state.mark.add_plane(np.arange(1600), fit={"plane": plane, "circles": list(circles)})
    host.window().project_state.mark.select(gid, "plane", 0)
    host.face.show_uv_for_selection()
    wait_for_result(qtbot, lambda: host.face.has_current_map, timeout=30_000)
    return gid


def sticker_face(features=STICKERS):
    """Return a slightly tilted surface with raised or recessed marks and sampled rims."""
    random = np.random.default_rng(0)
    xy = random.uniform(-60., 60., (216_000, 2))
    heights = 0.0003 * xy[:, 0] + random.normal(0., 0.015, len(xy))
    keep = np.ones(len(xy), dtype=bool)
    for x, y, height in features:
        inside = np.hypot(xy[:, 0] - x, xy[:, 1] - y) < RADIUS_MM
        heights[inside] += height
        keep &= ~inside | (random.random(len(xy)) < 0.3)
    points = [np.column_stack((xy[keep], heights[keep]))]
    for x, y, _ in features:
        angle = random.uniform(0., 2 * np.pi, 1_500)
        rim_x = x + RADIUS_MM * np.cos(angle)
        rim_y = y + RADIUS_MM * np.sin(angle)
        rim_z = 0.0003 * rim_x + random.normal(0., 0.015, len(angle))
        points.append(np.column_stack((rim_x, rim_y, rim_z)))
    return np.vstack(points)


def marker_circles(face):
    """Read the fitted circles of the group shown on the Face dock."""
    return face.edits.active_plane()["fit"].get("circles", ())


def face_coordinates(face, xyz):
    """Project a scan point onto the face's local axes."""
    basis = face.edits.aux(face.face.displayed_map.plane_entry)["uv_basis"]
    offset = np.asarray(xyz) - basis["center"]
    return float(offset @ basis["u"]), float(offset @ basis["v"])


def map_point(face, u, v):
    """Locate a face coordinate on the plot widget."""
    plot = face.face.plots.map.getViewBox()
    return face.face.plots.widget.mapFromScene(plot.mapViewToScene(QPointF(u, v)))


def screen_point(face, xyz):
    """Locate a scan point on the face plot widget."""
    return map_point(face, *face_coordinates(face, xyz))


def select_region(qtbot, face, center, half_width=13.0):
    """Select a square around a marker on the map."""
    u, v = face_coordinates(face, center)
    start = map_point(face, u - half_width, v - half_width)
    end = map_point(face, u + half_width, v + half_width)
    viewport = face.face.plots.widget.viewport()
    assert viewport.rect().contains(start) and viewport.rect().contains(end)
    drag(viewport, start, end, Qt.ControlModifier)
    wait_for_result(qtbot, face.face.fit_region_btn.isEnabled)


def open_candidates(qtbot, face, *, timeout=15_000):
    """Run Detect and find its visible review dialog."""
    face.face.features.feat_detect_btn.click()

    def candidates():
        return [dialog for dialog in face.findChildren(QDialog)
                if dialog.isVisible() and any(control.text() == "Accept checked"
                                             for control in dialog.findChildren(type(face.face.features.feat_detect_btn)))]

    wait_for_result(qtbot, lambda: bool(candidates()), timeout=timeout)
    dialog, = candidates()
    return dialog, dialog.findChild(QTableView)


@dataclass
class FaceTrial:
    """The open window and the current face's editable plane."""

    window: ProjectWindow
    qtbot: object
    plane_id: int
    messages: list[str]

    @property
    def mark(self):
        return self.window.mark_page

    @property
    def view(self):
        return self.mark.face

    @property
    def region(self):
        return self.mark.edits.get_plane(self.plane_id)

    @property
    def geometry(self):
        return self.region["fit"]["plane"]

    @property
    def circles(self):
        return (self.region["fit"] or {}).get("circles") or []

    def ready(self):
        """Wait for the plane's calculations to finish."""
        self.qtbot.waitUntil(lambda: not (self.mark.window().job_queue.sequence.busy or self.view.region_fit_pending),
                            timeout=15_000)

    def add_plane(self, geometry):
        """Add another fitted plane from the fixture's scan."""
        return self.window.project_state.mark.add_plane(self.region["indices"], fit={"plane": geometry})

    def choose_plane(self, identifier=None):
        """Choose a plane via the Browser."""
        identifier = self.plane_id if identifier is None else identifier
        self.mark.browser.tree.setCurrentIndex(tree_row(self.mark.browser.tree, ("plane", identifier)))
        self.view.show_uv_for_selection()

    def wait_for_map(self):
        """Wait for the selected face's map to be available."""
        self.qtbot.waitUntil(lambda: self.view.has_current_map, timeout=60_000)

    def coordinates(self, xyz):
        """Project a scan point onto the currently displayed axes."""
        basis = self.mark.edits.aux_peek(self.mark.face.displayed_map.plane_entry)["uv_basis"]
        relative = np.asarray(xyz, dtype=float) - basis["center"]
        return float(relative @ basis["u"]), float(relative @ basis["v"])

    def select_region(self, center, half_width=13.0):
        """Select a region of the current map in its own coordinates."""
        u, v = self.coordinates(center)
        self.view.apply_map_region(u - half_width, u + half_width, v - half_width, v + half_width)

    def fit_clicked_marker(self, xyz):
        """Arm the ordinary Fit marker tool, click a point, and wait for it."""
        control = self.view.uv_fit_circle_btn
        assert control.isEnabled()
        control.click()
        assert control.isChecked()
        assert self.view.click_map(*self.coordinates(xyz))
        self.ready()

    def fit_region_marker(self):
        """Fit the selected region through its button."""
        assert self.view.fit_region_btn.isEnabled()
        self.view.fit_region_btn.click()
        self.ready()

    def detect(self):
        """Run Detect and return the dialog and table if there are candidates."""
        self.mark.face.features.feat_detect_btn.click()
        self.ready()
        for dialog in self.mark.findChildren(QDialog):
            if dialog.isVisible() and dialog.windowTitle() == "Circular feature candidates":
                return dialog, dialog.findChild(QTableView)
        return None, None

    def accept(self, dialog, table, checked=None):
        """Apply the reviewed candidate selection and wait for the fit."""
        if checked is not None:
            model = table.model()
            for row in range(model.rowCount()):
                state = Qt.Checked if row in checked else Qt.Unchecked
                assert model.setData(model.index(row, 0), state, Qt.CheckStateRole)
        button(dialog, "Accept checked").click()
        self.ready()


@pytest.fixture
def make_face(tmp_path, qtbot):
    windows = []

    def create(points, normal=(0., 0., 1.), *, wait=True, configure=None):
        root = tmp_path / f"project-{len(windows)}"
        root.mkdir()
        write_ply_xyz(root / "face.ply", points)
        save_scans(root, ScanSet([Scan("face", "face.ply", fixed=True, n_points=len(points))]))
        save_settings(root, CloudetSettings(
            registration=RegistrationParams(use_edges=False, use_photogrammetry=False),
        ))
        window = ProjectWindow(root)
        windows.append(window)
        messages = []
        window.statusBar().messageChanged.connect(messages.append)
        window.show()
        window.toolbar.commands["mark"].trigger()
        mark = window.mark_page
        qtbot.waitUntil(lambda: mark.state.open_scan == "face" and mark.state.base_display_xyz is not None, timeout=15_000)
        plane = {"normal": list(normal), "d": 0.,
                 "mad_sigma_mm": 0.015, "threshold_mm": 0.5, "n_points": len(points), "status": "ok"}
        group = mark.window().project_state.mark.add_plane(np.arange(len(mark.state.full_points)), fit={"plane": plane})
        trial = FaceTrial(window, qtbot, group, messages)
        if configure is not None:
            configure(trial)
        trial.choose_plane(0)
        if wait:
            trial.wait_for_map()
        return trial

    yield create
    for window in reversed(windows):
        if window.closed:
            continue
        mark = window.mark_page
        qtbot.waitUntil(lambda: not mark.window().job_queue.sequence.busy, timeout=15_000)
        for dialog in window.findChildren(QDialog):
            dialog.close()
        window.mark_page.window().project_state.mark.discard_all()
        assert window.close()
