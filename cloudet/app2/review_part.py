"""The old window's Review in the new window (layout design R3, 12-02 early morning): the same display — the zoomed 3D
view, the 2D map, the two sections (u and v) whose lines are drawn on the zoomed view and on the map, the legend
with each scan's d and 1σ — built by the old window's own code (:class:`cloudet.ui.review_panel.ReviewPanel`'s
:meth:`build_body`), without its dock, scan list or 3D picking: the new window hands it a face (a plane or a
cylinder), the scans compared and how they are placed. The section lines are also drawn on the new window's 3D
view (where the face is)."""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QBoxLayout, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from cloudet.ui.review_panel import ReviewPanel

__all__ = ["EmbeddedReview"]


class _ScansStub:
    """What the reused display asks of the old window's scans panel."""

    def __init__(self, part):
        self.part = part

    @property
    def ms_transforms(self):
        return self.part.transforms

    def project_scan_ids(self):
        return list(self.part.scan_ids)

    def preload_overlay(self, sid):
        pass


class _FacesStub:
    def sync_depth(self, n, i):
        pass

    def face_picked(self, replace=False):
        pass

    def colour_mode(self):
        return ""


class _Host:
    """The window the reused display talks to: the new window's guard, settings and 3D view."""

    def __init__(self, newwin, part):
        self.newwin = newwin
        self.part = part
        self.scans_panel = _ScansStub(part)
        self.faces_panel = _FacesStub()
        self.workspace = "register"
        self.plotter = None  # the old window's main view: none here (the new window draws its own)

    def guard(self, fn, *, busy=False):
        return self.newwin.guard(fn)

    @property
    def settings(self):
        return self.newwin.settings

    @property
    def project_root(self):
        return self.newwin.project_root

    @property
    def registration_doc(self):
        return self.newwin.registration_doc

    def view_inputs_changed(self):
        self.part.draw_in_3d()

    def status(self, msg):
        self.newwin.status(msg)


class _ReviewControls(QWidget):
    """Keep the original controls, wrapping related controls together in narrow docks."""

    def __init__(self, row, split_at: int):
        super().__init__(row)
        strip = row.layout()
        self.groups = [QHBoxLayout(), QHBoxLayout()]
        for group in self.groups:
            group.setSpacing(strip.spacing())
        for i in range(strip.count()):
            self.groups[int(i >= split_at)].addItem(strip.takeAt(0))
        self.flow = QBoxLayout(QBoxLayout.LeftToRight, self)
        self.flow.setContentsMargins(0, 0, 0, 0)
        self.flow.setSpacing(strip.spacing())
        for group in self.groups:
            self.flow.addLayout(group)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        strip.addWidget(self)

    def resizeEvent(self, event):  # noqa: N802 (Qt)
        needed = sum(group.minimumSize().width() for group in self.groups) + self.flow.spacing()
        direction = QBoxLayout.LeftToRight if event.size().width() >= needed else QBoxLayout.TopToBottom
        if direction != self.flow.direction():
            self.flow.setDirection(direction)
            self.updateGeometry()
        super().resizeEvent(event)


class EmbeddedReview(ReviewPanel):
    """The Review of one face of an overlap: :meth:`show` with the face, the two scans' gaps and how to put a
    point (u, v) of the face in the registered frame (a plane's, or a cylinder unrolled)."""

    def __init__(self, newwin):
        self.newwin = newwin
        self.transforms: dict = {}
        self.scan_ids: list = []
        self.to_world = None
        self.title = ""
        super().__init__(_Host(newwin, self))
        self.widget = self.build_body()
        from cloudet.app2.render_visibility import render_while_visible

        render_while_visible(self.zoom)
        self.pick_row.hide()  # the overlap already supplies the face and its scan names
        _ReviewControls(self.zoom_controls, split_at=3)
        _ReviewControls(self.map_controls, split_at=7)

    def _build_zoom_column(self):
        column = super()._build_zoom_column()
        if QGuiApplication.platformName() in ("offscreen", "minimal"):
            # The old factory forces a native Qt widget. It cannot be
            # reparented reliably by the offscreen plugin when this dock floats.
            # Keep the controls and replace the view before attaching the column.
            from cloudet.app2.render_visibility import make_embedded_vtk_view

            old_host = self.zoom_host
            minimum = self.zoom.minimumSize()
            self.zoom.close()
            column.removeWidget(old_host)
            old_host.deleteLater()
            self.zoom_host = QWidget()
            self.zoom_host_lay = QVBoxLayout(self.zoom_host)
            self.zoom_host_lay.setContentsMargins(0, 0, 0, 0)
            self.zoom = make_embedded_vtk_view(self.zoom_host)
            self.zoom.set_background("white")
            self.zoom.setMinimumSize(minimum)
            self._zoom_style()
            self.zoom_host_lay.addWidget(self.zoom)
            column.addWidget(self.zoom_host, 1)
        return column

    # what differs from the old window: the face is handed over, the scans are the overlap's two
    def colour(self, sid: str) -> str:
        return self.newwin.view3d.colour(sid)

    def registered(self) -> dict:
        return self.transforms

    def sync_stale(self) -> None:
        pass

    def _show_band(self) -> None:
        if self.pick_label is not None:
            self.pick_label.setText(self.title)

    def show(self, face, gaps: dict, *, scans, transforms, to_world, title: str) -> None:
        """Show ``face`` and the scans' ``gaps`` ({scan: Gap}); ``to_world(u, v)``: a point of the face in the
        registered frame (for the section lines on the new window's 3D view)."""
        self.scan_ids = list(scans)
        self.checked = set(scans)
        self.transforms = dict(transforms)
        self.to_world = to_world
        self.title = title
        self.focus = None
        self._zoom_camera_set = False
        self._set_face(face, gaps)
        self.cross_u, self.cross_v = self._through(face, face.seed)
        self._show()

    def section_lines(self) -> list:
        """The two sections' lines on the face, in the registered frame: [(points along u at v = cross_v),
        (points along v at u = cross_u)]."""
        from cloudet.registration.face_gap import line_extent

        f = self.face
        if f is None or self.to_world is None:
            return []
        out = []
        for along, at in (("u", self.cross_v), ("v", self.cross_u)):
            lo, hi = line_extent(f, along, at)
            s = np.linspace(lo, hi, 40)
            out.append(np.array([self.to_world(x, at) if along == "u" else self.to_world(at, x) for x in s]))
        return out

    def draw_in_3d(self) -> None:
        """The section lines on the new window's 3D view (where the face is) — only while its overlap is the one
        looked at (a Review left behind draws nothing on another overlap's view)."""
        fr = getattr(self.newwin, "face_review", None)
        st = getattr(self.newwin, "scans_tab", None)
        if fr is None or st is None or fr.look is None or not fr.current or not st.same_look(fr.look):
            return
        lines = self.section_lines()
        self.newwin.view3d.set_overlay_lines(lines)
