"""Connect Measure's Browser, result panes and shared placed view."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from cloudet.data.files import project_reader
from cloudet.data.objects import Objects, load_objects
from cloudet.data.pose_files import lone_scan
from cloudet.gui.common.scene_content import CameraFit, SceneContent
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

class MeasurePage(QWidget):
    """Present the recorded faces and the scans that support them."""

    def __init__(self, window, placed):
        super().__init__()
        self.window = window
        self.placed = placed
        self.objects = Objects()
        self.settings = PickSettings(window)
        self.browser = MeasureBrowser(self.settings, placed.colour, self.select)
        self.faces = FaceDetails(window, self.apply_objects, self.show_fit_usage)
        self.next_pick = NextPick()
        self.edits = ObjectOperations(self)
        self.picks = PickOperations(self)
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
            "measure_review": QLabel("Choose a face in Objects."),
            "measure_build": QWidget(),
            "measure_dimensions": QWidget(),
        }
        for key, widget in panes.items():
            docks.add(key, PANE_TITLES[key], widget, scroll=key not in ("measure_browser", "measure_residuals"),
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
