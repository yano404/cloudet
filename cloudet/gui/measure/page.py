"""Connect Measure's Browser, result panes and shared placed view."""

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from cloudet.data.files import project_reader
from cloudet.data.objects import Objects, load_objects
from cloudet.data.pose_files import lone_scan
from cloudet.gui.common.scene_content import CameraFit, CloudMark, LabelledPoint, SceneContent
from cloudet.gui.measure.browser import MeasureBrowser, face_sources_text
from cloudet.gui.measure.face_details import FaceDetails
from cloudet.gui.measure.next_pick import NextPick
from cloudet.gui.measure.object_operations import ObjectOperations
from cloudet.gui.measure.pick_operations import PickOperations
from cloudet.gui.measure.pick_settings import PickSettings


PANE_TITLES = {
    "measure_browser": "Browser",
    "measure_card": "Measure",
    "measure_residuals": "Residuals",
    "measure_review": "Review",
    "measure_build": "Build",
    "measure_dimensions": "Dimensions",
}
PHOTO_MARK_COLOUR = "#193b78"  # Keep the photo marks consistent with Register.
SELECTED_MARK_COLOUR = "#b45309"  # Identify the selected point among its source's markers.
REVIEW_POINT_SIZE = 4  # Show coverage without obscuring the surrounding scan.
REVIEW_CONTEXT_COLOUR = "#dedfe4"  # Keep the unselected cloud as context for the measured region.

class MeasurePage(QWidget):
    """Present the recorded faces and the scans that support them."""

    def __init__(self, window, placed):
        super().__init__()
        self.window = window
        self.placed = placed
        self.objects = Objects()
        self.settings = PickSettings(window)
        self.browser = MeasureBrowser(self.settings, placed.colour, self.select)
        self.faces = FaceDetails(window, self.apply_objects, self.show_fit_usage, self._show_review_marks)
        self.next_pick = NextPick()
        self.edits = ObjectOperations(self)
        self.picks = PickOperations(self)
        self.faces.review.open_scan.connect(self._open_scan)
        self.faces.review.set_photo_use.connect(self._set_photo_use)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.browser)
        self.card = self._make_card()
        self._mount_panes()

    def _make_card(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.next_pick)
        self.selection = QLabel("")
        self.selection.setTextFormat(Qt.PlainText)
        self.selection.setObjectName("card")
        self.selection.setWordWrap(True)
        self.selection.hide()
        layout.addWidget(self.selection)
        layout.addWidget(self.faces.card)
        layout.addStretch(1)
        return panel

    def _mount_panes(self):
        docks = self.window.dockset
        panes = {
            "measure_browser": self,
            "measure_card": self.card,
            "measure_residuals": self.faces.residuals,
            "measure_review": self.faces.review,
            "measure_build": QWidget(),
            "measure_dimensions": QWidget(),
        }
        for key, widget in panes.items():
            docks.add(key, PANE_TITLES[key], widget,
                      scroll=key not in ("measure_browser", "measure_residuals", "measure_review"),
                      workspace="measure")
            self.window.view_controls.add_dock(key, PANE_TITLES[key])

    def enter(self):
        """Read saved assignments and show the solution's scans without caching to disk."""
        view = self.window.project_state.view
        if view.root is None:
            return
        self.window.files.reload_registration()
        view = self.window.project_state.view
        self.window.position_visibility.load(view.root)
        self.faces.reload()
        try:
            with project_reader(view.root):
                self.apply_objects(load_objects(view.root) or Objects())
            self.browser.show_notice("")
        except (OSError, ValueError) as error:
            self.apply_objects(Objects())
            self.browser.show_notice(f"Could not read objects: {error}")
        self.settings.load(view.settings)
        self._show_scans(view)

    def leave(self):
        """Stop adopting read results when another workspace takes over."""
        self.faces.cancel_pending_reads()

    def _open_scan(self, scan):
        self.window.guard(lambda: self._show_register_scan(scan), workspace="measure")

    def _show_register_scan(self, scan):
        self.window.set_workspace("register")
        panes = self.window.register_panes
        panes.tabs.setCurrentWidget(panes.scans_tab.page)
        panes.scans_tab.select_scan(scan)

    def _set_photo_use(self, point, use):
        selection = self.faces.selection
        if selection is not None:
            self.window.guard(lambda: self.edits.set_photo_use(selection[0].id, point, use), workspace="measure")

    def _show_review_marks(self, residuals, source, selected_point):
        clouds, labels, photo_marks = [], [], []
        region = None
        if residuals is not None and source is not None and source.scan is not None:
            points = residuals.scan_points.get(source.index)
            if points is not None:
                colour = self.placed.colour(source.scan)
                clouds.append(CloudMark(source.index, points.xyz, colour, REVIEW_POINT_SIZE, front=True))
                region = points, colour
        elif residuals is not None:
            names = [point.name for point in source.comparison.points] if source is not None else []
            if selected_point is not None and selected_point not in names:
                names.append(selected_point)
            for name in names:
                points = residuals.photo_points.get(name)
                if points is not None:
                    selected = name == selected_point
                    colour = SELECTED_MARK_COLOUR if selected else PHOTO_MARK_COLOUR
                    labels.append(LabelledPoint(name, points.xyz[0], colour, name if selected else "",
                                                size=7 if selected else 4, symbol="circle", front=True))
                    photo_marks.append((points.uv[0], colour))
        self.faces.residuals.highlight_points(region, photo_marks)
        content = self.placed.content
        if content is not None and (clouds or labels or content.clouds or content.points):
            context = REVIEW_CONTEXT_COLOUR if clouds or labels else None
            self.placed.restyle(replace(content, clouds=tuple(clouds), points=tuple(labels), fit=CameraFit.KEEP,
                                        uniform_scan_colour=context))

    def _show_scans(self, view):
        fixed = lone_scan(view.root, view.scans) if not view.transforms else None
        placed = tuple(scan for scan in view.scans if scan.id in view.transforms or scan.id == fixed)
        visible = tuple(scan.id for scan in placed if self.window.position_visibility.includes(scan.position_key))
        label = "scans shown: all" if visible and len(placed) == len(visible) else f"scans shown: {len(visible)}"
        fit = CameraFit.SCENE if self.placed.content is None else CameraFit.KEEP
        prefix = "scan's own axes · " if fixed else "registered · "
        self.placed.show_focus(SceneContent(scans=visible, label=label, scan_opacity=1.0, fit=fit,
                                            own_axes=fixed is not None, caption_prefix=prefix))

    def apply_objects(self, objects):
        """Refresh the Browser with the saved object assignments."""
        self.objects = objects
        self.browser.fill(objects)
        self.next_pick.set_destinations(self.face_choices())
        self.show_fit_usage(self.faces.record)

    def show_fit_usage(self, record):
        """Mark the assigned sources represented in the current result."""
        self.browser.show_fit_usage(self.objects, record)

    def face_name(self, identity):
        """Describe the face in its object's scope."""
        face, owner = self.objects.face(identity), self.objects.owner(identity)
        return f"{owner.name} › {face.name}" if owner is not None else face.name

    def face_choices(self):
        """List each face using its stable identity and displayed name."""
        return [(face.id, self.face_name(face.id)) for _, face in self.objects.faces()]

    def select(self, selection):
        """Describe the object, face or source selected in the Browser."""
        self.edits.select(selection)
        text = ""
        face = None
        title = ""
        if selection:
            kind, *key = selection
            if kind == "object":
                owner = self.objects.object(key[0])
                text = owner.name
            elif kind == "unassigned":
                text = "Unassigned"
            else:
                face = self.objects.face(key[0])
                title = self.face_name(face.id)
                text = f"{title}\n{face_sources_text(face)}"
                if kind == "source":
                    text += "\n" + face.sources[key[1]].label()
        self.browser.show_card(text.partition("\n")[0])
        self.selection.setText(text)
        self.selection.setVisible(bool(text) and face is None)
        self.faces.select(face, title)
