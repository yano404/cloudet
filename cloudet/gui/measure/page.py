"""Connect Measure's Browser, result panes and shared placed view."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from cloudet.data.objects import Objects
from cloudet.gui.common.frame import PANE_TITLES
from cloudet.gui.measure.browser import MeasureBrowser
from cloudet.gui.measure.build_operations import BuildOperations
from cloudet.gui.measure.catalogue_loading import MeasureCatalogue
from cloudet.gui.measure.face_details import FaceDetails
from cloudet.gui.measure.face_search import FaceSearch
from cloudet.gui.measure.inspection_view import InspectionView
from cloudet.gui.measure.next_pick import NextPick
from cloudet.gui.measure.object_operations import ObjectOperations
from cloudet.gui.measure.pick_operations import PickOperations
from cloudet.gui.measure.pick_settings import PickSettings
from cloudet.gui.measure.selection_view import MeasureSelectionView
from cloudet.gui.measure.stages import MeasureStage, MeasureStages
from cloudet.gui.measure.viewport import MeasureViewport


class MeasurePage(QWidget):
    """Present the recorded faces and the scans that support them."""

    def __init__(self, window, placed):
        super().__init__()
        self.window = window
        self.objects = Objects()
        self.viewport = MeasureViewport(self, placed)
        self.selection_view = MeasureSelectionView(self)
        self.previous_solution_name = None
        self.stage = MeasureStage.FACES
        self.settings = PickSettings(window, lambda: self.inspection.refresh(self.faces.record))
        self.browser = MeasureBrowser(self.settings, placed.colour, self.selection_view.select, self.selection_view.source_order)
        self.faces = FaceDetails(self)
        self.next_pick = NextPick()
        self.add_mark_plane = QPushButton("Add Mark plane to this face")
        self.add_mark_plane.hide()
        self.face_search = FaceSearch(self)
        self.stages = MeasureStages(
            self.choose_stage, lambda: self.window.guard(self.face_search.start, workspace="measure"),
            self.face_search.cancel, lambda: self.open_register("objects"), lambda: self.open_register("solutions"),
        )
        self.edits = ObjectOperations(self)
        self.picks = PickOperations(self)
        self.assembly = BuildOperations(self)
        self.browser.mount_build_actions(self.assembly.actions)
        self.inspection = InspectionView(self)
        self.browser.mount_inspection(self.inspection.panel)
        self.catalogue = MeasureCatalogue(window, self._show_objects, self.browser.show_notice, self.faces.reload)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.browser)
        self.card = self._make_card()
        self._mount_panes()
        window.catalogue_edits.subscribe("measure", self._restore_catalogue, fitted=self.faces.show_record,
                                         reload_fit=self.faces.reload)

    @property
    def placed(self):
        """The placed scan view used by Measure."""
        return self.viewport.placed

    @property
    def coordinates(self):
        """Conversions between displayed and saved survey coordinates."""
        return self.viewport.coordinates

    @property
    def mark_guide(self):
        """The Mark plane currently offered for face assignment."""
        return self.selection_view.mark_guide

    def _make_card(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.next_pick)
        layout.addWidget(self.add_mark_plane)
        self.solution_notice = QLabel()
        self.solution_notice.setTextFormat(Qt.PlainText)
        self.solution_notice.setObjectName("card")
        self.solution_notice.setWordWrap(True)
        self.solution_notice.hide()
        layout.addWidget(self.solution_notice)
        self.retry_solution = QPushButton("Try again")
        self.retry_solution.clicked.connect(self._retry_solution)
        self.retry_solution.hide()
        self.solution_retry_action = None
        layout.addWidget(self.retry_solution, 0, Qt.AlignLeft)
        self.selection = QLabel("")
        self.selection.setTextFormat(Qt.PlainText)
        self.selection.setObjectName("card")
        self.selection.setWordWrap(True)
        self.selection.hide()
        layout.addWidget(self.selection)
        self.nominal = QPushButton("Use nominal size…")
        self.nominal.clicked.connect(lambda: self.window.guard(self.assembly.use_nominal_size, workspace="measure"))
        self.nominal.hide()
        layout.addWidget(self.nominal)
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
            "measure_build": self.assembly.build,
            "measure_dimensions": self.assembly.dimensions,
        }
        for key, widget in panes.items():
            docks.add(key, PANE_TITLES["measure"][key], widget,
                      scroll=key in {"measure_card", "measure_residuals", "measure_review"},
                      workspace="measure")
            self.window.view_controls.add_dock(key)

    def enter(self):
        """Read saved assignments and show the solution's scans without caching to disk."""
        view = self.window.project_state.view
        if view.root is None:
            return
        self.window.files.reload_registration()
        view = self.window.project_state.view
        self.window.position_visibility.load(view.root)
        self.faces.prepare_reload(entering=True)
        self.catalogue.refresh()
        self.settings.load(view.settings)
        self.viewport.show_scans(view)
        self.face_search.refresh()
        self.choose_stage(self.stage)

    def leave(self):
        """Stop adopting read results when another workspace takes over."""
        self.placed.pause_loading()
        self.catalogue.cancel()
        self.faces.cancel_pending_reads()
        self.assembly.history.cancel()

    def show_solution_notice(self, message, *, retry=None):
        """Keep the result of an adjustment change alongside the measured face."""
        self.solution_notice.setText("SOLUTION CHANGED\n" + message if message else "")
        self.solution_notice.setVisible(bool(message))
        self.solution_retry_action = retry
        self.retry_solution.setVisible(retry is not None)

    def _retry_solution(self):
        if self.solution_retry_action is not None:
            self.window.guard(self.solution_retry_action, workspace="measure")

    def show_previous_solution(self, name):
        """Name the previous Measure solution while the workspace is active."""
        self.previous_solution_name = name
        self.window.show_solution_caption()

    def open_scan_review(self, scan):
        """Open the largest available overlap of the chosen scan in Register."""
        self.window.set_workspace("register")
        panes = self.window.register_panes
        panes.tabs.setCurrentWidget(panes.scans_tab.page)
        panes.scans_tab.open_scan_review(scan)

    def refresh_review_marks(self):
        """Draw the current Review selection in both views."""
        self.viewport.refresh_review_marks()

    def choose_scene_item(self, item, modifiers=None):
        """Dispatch an action on a mark in the placed view."""
        self.viewport.choose_scene_item(item, modifiers)

    def open_register(self, pane):
        """Take the operator to the requested prerequisite in Register."""
        self.window.set_workspace("register")
        panes = self.window.register_panes
        tab = panes.objects_tab if pane == "objects" else panes.solutions_tab
        panes.tabs.setCurrentWidget(tab.page)

    def stage_panes(self):
        """Return the panes available in the current stage."""
        stage = self.stage
        extras = {MeasureStage.FACES: (), MeasureStage.INSPECT: ("measure_residuals", "measure_review"),
                  MeasureStage.BUILD: ("measure_build", "measure_dimensions")}
        return "measure_browser", "measure_card", *extras[stage]

    def choose_stage(self, stage):
        """Keep the main view and show only the panes used in the chosen stage."""
        before, self.stage = self.stage, stage
        if before is MeasureStage.BUILD and stage is not before:
            self.assembly.cancel()
            self.assembly.toggle_axes(False)
        self.assembly.actions.setVisible(stage is MeasureStage.BUILD)
        self.next_pick.setVisible(stage is MeasureStage.FACES)
        self.add_mark_plane.hide()
        names = self.stage_panes()
        self.browser.show_inspection(stage is MeasureStage.INSPECT)
        for name in self.window.dockset.names_of("measure"):
            self.window.dockset.docks[name].setVisible(name in names)
        self.window.view_controls.select("measure", available=names)
        if stage is MeasureStage.INSPECT:
            self.window.dock_layout.expand_visible_splits()
            self.inspection.enter()
        if self.catalogue_selection is not None:
            self.faces.select(self.catalogue_selection)
        self.faces.card.setVisible(stage is MeasureStage.INSPECT and self.selected_face is not None)
        self.update_nominal()
        self.refresh_face_guides()

    def unfound_faces(self):
        """Count catalogued faces lacking any acquired or manually assigned scan."""
        return len(self.objects.faces()) - len(self.found_faces())

    def found_faces(self):
        """Identify catalogued faces with a scan in the displayed acquisition."""
        return frozenset(face.id for _, face in self.objects.faces() if self._face_has_scan(face))

    def _face_has_scan(self, face):
        acquired = self.face_search.result(face.id)
        return bool(face.sources or (acquired is not None and acquired.sources))

    def update_face_stage(self):
        """Update guidance and counts from the current objects and saved inputs."""
        pairs = self.objects.faces()
        found = len(self.found_faces())
        self.stages.show_counts(found, len(pairs), len(self.inspection.issues), inspected=self.inspection.ready,
                                updating=not self.inspection.panel.issues.isEnabled())
        notice, destination = "", None
        photo = self.face_search.guides.photos
        if not pairs:
            notice, destination = "Create objects in Register › Objects.", "objects"
        elif not self.survey_poses():
            notice, destination = "Choose the solution Measure uses in Register › Solutions.", "solutions"
        elif not any(name in photo for _, face in pairs for name in face.photo):
            notice = "No photogrammetry: select a face and add points by hand with P."
        elif not found:
            notice = "Find the faces that have photogrammetry points."
        can_find = bool(pairs and photo and self.survey_poses() and not self.window.files.read_only)
        if self.window.workspace != "measure":
            return
        self.stages.show_context(self.stage, notice, destination, can_find, self.face_search.running)

    def refresh_face_guides(self):
        """Update the catalog and its 3D scene as face results arrive."""
        if self.window.workspace != "measure":
            return
        record = self.faces.record
        self.browser.show_acquisition(self.objects, self.face_search.result, bool(self.face_search.guides.photos),
                                      record, self.inspection.approved if self.inspection.ready else ())
        self.update_face_stage()
        self.viewport.refresh_scene()

    def survey_poses(self):
        """Return the placements used by the measurement views."""
        return self.viewport.survey_poses()

    def focus(self, point):
        """Focus on a point specified in the measured survey coordinates."""
        self.viewport.focus(point)

    def show_display_axes(self, enabled):
        """Use aligned coordinates when the displayed assembly has a frame."""
        self.viewport.show_display_axes(enabled)

    def survey_ray(self):
        """Return the pointer ray in the saved survey frame."""
        return self.viewport.coordinates.survey_ray()

    def run_edit(self, status, steps):
        """Start a saved Measure edit with the shared input guard."""
        self.window.files.require_editable()
        self.window.status_now(status, workspace="measure")
        self.window.run_steps(status, steps, workspace="measure")

    def apply_objects(self, objects, *, refitting=False):
        """Refresh assignments and clear the displayed fit when these inputs will be refitted."""
        self.catalogue.cancel()
        if refitting:
            self.faces.show_record(None)
        self._show_objects(objects)
        self.catalogue.refresh()

    def _restore_catalogue(self, restored, _message):
        self.apply_objects(restored.objects, refitting=restored.refit)
        if restored.face is not None:
            self.browser.choose_face(restored.face)

    def _show_objects(self, objects):
        self.objects = objects
        self.browser.fill(objects)
        self.show_fit_usage(self.faces.record, retained=self.faces.retained)

    def show_fit_usage(self, record, *, retained=None):
        """Mark the assigned sources represented in the current result."""
        self.browser.show_fit_usage(self.objects, record)
        self.assembly.show_record(record, retained=retained)
        self.refresh_face_guides()
        self.update_nominal()

    def face_name(self, identity):
        """Describe the face in its object's scope."""
        return self.selection_view.face_name(identity)

    @property
    def selected_face(self):
        """The face selected for edits, Pick and the result panes."""
        return self.selection_view.selected_face

    @property
    def catalogue_selection(self):
        """The current object, face or source choice."""
        return self.selection_view.choice

    def update_nominal(self):
        """Show nominal-size editing for the object being built."""
        self.nominal.setVisible(self.stage is MeasureStage.BUILD and self.assembly.owner is not None and not self.window.files.read_only)
        description = self.assembly.describe_object()
        if description:
            self.selection.setText(description)
