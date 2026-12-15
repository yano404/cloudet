"""Connect Measure's Browser, result panes and shared placed view."""

from PySide6.QtWidgets import QPushButton, QVBoxLayout, QWidget

from cloudet.data.objects import Objects
from cloudet.gui.common.notices import ADD_SCANS_PROMPT, Notice
from cloudet.gui.project_selection import ScanKey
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
from cloudet.gui.measure.timeline_view import TimelineView
from cloudet.gui.measure.viewport import MeasureViewport


class MeasurePage(QWidget):
    """Present the recorded faces and the scans that support them."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window

    def prepare_measure_panes(self, placed):
        """Build the panes before attaching the page to shared controls and state."""
        window = self.window
        self.objects = Objects()
        self.viewport = MeasureViewport(self, placed)
        self.selection_view = MeasureSelectionView(self)
        self.previous_solution_name = None
        self.stage = MeasureStage.FACES
        self._shown_panes = ()
        self.settings = PickSettings(window, lambda: self.inspection.refresh(self.faces.record))
        self.browser = MeasureBrowser(self.settings, window.objects_model, window.project_state,
                                      self.selection_view.present_choice)
        self.faces = FaceDetails(self)
        self.next_pick = NextPick()
        self.add_mark_plane = QPushButton("Add Mark plane to this face")
        self.add_mark_plane.hide()
        self.face_search = FaceSearch(self)
        self.stages = MeasureStages(
            self.choose_stage, lambda: self.window.guard(self.face_search.start, workspace="measure"),
            self.face_search.cancel, {
                "mark": lambda: window.set_workspace("mark"),
                "objects": lambda: self.open_register("objects"),
                "solutions": lambda: self.open_register("solutions"),
            },
        )
        self.browser.mount_find_actions(self.stages.find, self.stages.cancel)
        self.browser.mount_face_controls(self.next_pick, self.add_mark_plane)
        self.edits = ObjectOperations(self)
        self.picks = PickOperations(self)
        self.assembly = BuildOperations(self)
        self.browser.mount_build_actions(self.assembly.actions)
        self.inspection = InspectionView(self)
        self.browser.mount_inspection(self.inspection.panel)
        self.catalogue = MeasureCatalogue(window, self._show_objects, self.browser.show_notice, self.faces.reload)
        self.timeline = TimelineView(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.browser)
        self._mount_cards()
        self._mount_panes()
        self.assembly.results.panel.comparison_changed.connect(self.show_stage_panes)

    def attach_measure_state(self):
        """Connect the completed page to project changes and shared selection."""
        window = self.window
        self.edits.bind_face_visibility_key()
        window.catalogue_edits.subscribe("measure", self._restore_catalogue, fitted=self.faces.show_record,
                                         reload_fit=self._refresh_restored_findings)
        window.project_state.subscribe(self._shared_choice_changed)

    def _shared_choice_changed(self, parts):
        self.face_search.update_face_guides(parts)
        self.catalogue.adopt_catalogue_changes(parts)
        if "catalogue_objects" in parts and self.window.workspace == "measure":
            self.timeline.refresh_timeline()
        if "selection" in parts and self.window.workspace == "measure":
            self.selection_view.present_mark_guide()
        if parts & {"project", "measure_solution_notice"}:
            self._reflect_solution_notice()

    @property
    def mark_guide(self):
        """The Mark plane currently offered for face assignment."""
        return self.selection_view.offered_mark_guide

    def _mount_cards(self):
        self.solution_notice = Notice(role="card")
        self.solution_notice.hide()
        self.retry_solution = QPushButton("Try again")
        self.retry_solution.clicked.connect(self._retry_solution)
        self.retry_solution.hide()
        self.browser.mount_solution_notice(self.solution_notice, self.retry_solution)
        self.nominal = QPushButton("Use nominal size…")
        self.nominal.clicked.connect(lambda: self.window.guard(self.assembly.use_nominal_size, workspace="measure"))
        self.nominal.hide()
        self.assembly.actions.layout().addWidget(self.nominal)

    def _mount_panes(self):
        docks = self.window.dockset
        panes = {
            "measure_browser": self,
            "measure_residuals": self.faces.residuals,
            "measure_review": self.faces.review,
            "measure_build": self.assembly.results.panel,
            "measure_timeline": self.timeline,
        }
        for key, widget in panes.items():
            docks.add(key, widget)

    def enter(self):
        """Read saved assignments and show the solution's scans without caching to disk."""
        view = self.window.project_state.view
        if view.root is None:
            return
        self.window.position_visibility.load(view.root)
        self.faces.prepare_reload(entering=True)
        self.catalogue.refresh()
        self.browser.show_catalogue_choice()
        self.settings.load(view.settings)
        self.viewport.show_scans(view)
        self.face_search.refresh()
        self.timeline.refresh_timeline()
        self.choose_stage(self.stage)

    def leave(self):
        """Stop adopting read results when another workspace takes over."""
        self.timeline.show_current_state(reload=False)
        self.viewport.placed.pause_loading()
        self.faces.cancel_pending_reads()
        self.assembly.history.cancel()

    def _reflect_solution_notice(self):
        notice = self.window.project_state.view.measure_solution_notice
        self.solution_notice.set_notice("SOLUTION CHANGED\n" + notice.message if notice is not None else "")
        self.retry_solution.setVisible(notice is not None and notice.can_retry)

    def _retry_solution(self):
        self.window.guard(self.faces.reload, workspace="measure")

    def show_previous_solution(self, name):
        """Name the previous Measure solution while the workspace is active."""
        self.previous_solution_name = name
        self.window.show_solution_caption()

    def open_scan_review(self, scan):
        """Open the largest available overlap of the chosen scan in Register."""
        self.window.navigate("register", "review", ScanKey(scan))

    def open_register(self, pane):
        """Take the operator to the requested prerequisite in Register."""
        self.window.navigate("register", pane)

    def stage_panes(self):
        """Return the panes available in the current stage."""
        timeline = ("measure_timeline",) if self.timeline.rows else ()
        if self.timeline.preview is not None and not self.assembly.editing_history:
            return ("measure_browser", *timeline)
        stage = self.stage
        if stage is MeasureStage.BUILD:
            return "measure_browser", "measure_build", *timeline
        if stage is MeasureStage.FACES and self.previous_solution_name and self.assembly.results.panel.comparing:
            return "measure_browser", "measure_build", *timeline
        if self.selected_face is not None and self.faces.record is not None:
            return "measure_browser", "measure_residuals", "measure_review", *timeline
        return "measure_browser", *timeline

    def show_stage_panes(self, *, force=False):
        """Apply stage visibility only when the available panes change."""
        names = self.stage_panes()
        if self.window.workspace == "measure" and (force or names != self._shown_panes):
            self._shown_panes = names
            for name in self.window.dockset.names_of("measure"):
                self.window.dockset.docks[name].setVisible(name in names)
            self.window.view_controls.select("measure", available=names)
            self.window.dockset.size_visible_default_splits()

    def choose_stage(self, stage):
        """Keep the main view and show only the panes used in the chosen stage."""
        before, self.stage = self.stage, stage
        if before is MeasureStage.BUILD and stage is not before:
            self.assembly.cancel()
            self.assembly.toggle_axes(False)
        self.assembly.actions.setVisible(stage is MeasureStage.BUILD)
        self.next_pick.setVisible(stage is MeasureStage.FACES and self.selected_face is not None)
        self.next_pick.new_face.setVisible(stage is MeasureStage.FACES)
        if stage is not MeasureStage.FACES or before is not stage:
            self.browser.face_name_editor.hide()
        self.browser.show_inspection(stage is MeasureStage.INSPECT)
        self.show_stage_panes(force=True)
        if stage is MeasureStage.INSPECT:
            self.inspection.enter()
        elif before is MeasureStage.INSPECT:
            self.inspection.dismiss_finding_status()
        if self.catalogue_selection is not None:
            self.faces.select(self.catalogue_selection)
        self.faces.card.setVisible(stage is not MeasureStage.BUILD and self.selected_face is not None)
        self.update_nominal()
        self.refresh_face_guides()

    def unfound_faces(self):
        """Count catalogued faces lacking any acquired or manually assigned scan."""
        return len(self.objects.faces()) - len(self.found_faces())

    def found_faces(self):
        """Identify catalogued faces with a scan in the displayed acquisition."""
        return frozenset(face.id for _, face in self.objects.faces() if self._face_has_scan(face))

    def _face_has_scan(self, face):
        if self.timeline.preview is not None:
            record = self.timeline.preview.record
            value = record.body["faces"].get(face.id, {}) if record is not None else {}
            return any(source.get("scan") is not None for source in value.get("sources", ()))
        acquired = self.face_search.result(face.id)
        return bool(face.sources or (acquired is not None and acquired.sources))

    def update_face_stage(self):
        """Update guidance and counts from the current objects and saved inputs."""
        pairs = self.objects.faces()
        placed = bool(self.viewport.survey_poses())
        guide_status = self.face_search.guide_status if placed and self.timeline.preview is None else ""
        found = len(self.found_faces())
        self.stages.show_counts(guide_status or found, len(pairs), len(self.inspection.issues),
                                inspected=self.inspection.ready,
                                updating=self.inspection.updating,
                                built=self.assembly.results.shown_quantity_count, marked=len(self.assembly.results.marked),
                                rebuilding=self.assembly.results.rebuilding)
        notice, destination = "", None
        photo = self.face_search.guides.photos
        has_photo = any(name in photo for _, face in pairs for name in face.photo)
        if not self.window.project_state.view.scans:
            notice, destination = ADD_SCANS_PROMPT, "mark"
            self.stages.destinations["mark"].setEnabled(not self.window.files.read_only)
        elif not pairs:
            notice, destination = "No objects yet\nCreate objects and faces in Register › Objects.", "objects"
        elif not placed:
            notice, destination = "No solution for Measure\nChoose a solution in Register › Solutions.", "solutions"
        elif not guide_status and not has_photo and not found:
            notice = "No photogrammetry\nSelect a face and add its points with P."
        elif not guide_status and not found:
            notice = ("No faces measured yet\nFind faces from photogrammetry locates faces in all registered scans. "
                      "Inspect shows the measured faces and where their sources disagree.")
        can_find = bool(has_photo and placed and not guide_status and not self.window.files.read_only
                        and not self.timeline.historical)
        if self.window.workspace != "measure":
            return
        self.stages.show_context(self.stage, notice, destination, can_find, self.face_search.running)
        self.show_stage_panes()

    def refresh_face_guides(self):
        """Update the catalog and its 3D scene as face results arrive."""
        if self.window.workspace != "measure":
            return
        if self.timeline.preview is None:
            self.browser.show_acquisition(self.objects, self.face_search.result, bool(self.face_search.guides.photos),
                                          issues=self.inspection.issues if self.inspection.ready else (),
                                          approved=self.inspection.approved if self.inspection.ready else ())
        self.selection_view.present_mark_guide()
        self.update_face_stage()
        self.viewport.refresh_scene()

    def run_edit(self, status, steps):
        """Start a saved Measure edit with the shared input guard."""
        self.window.files.require_editable()
        self.window.status_now(status, workspace="measure")
        self.window.run_steps(status, steps, workspace="measure")

    def apply_objects(self, objects, *, refitting=False):
        """Refresh assignments and clear the displayed fit when these inputs will be refitted."""
        if refitting:
            self.faces.show_record(None)
        self.window.project_state.publish_objects(objects)

    def _restore_catalogue(self, restored, _message):
        self.apply_objects(restored.objects, refitting=restored.refit is not None)
        if restored.face is not None:
            self.browser.choose_face(restored.face)

    def _refresh_restored_findings(self, restored):
        if restored.approval_version is not None and restored.face is not None:
            updated = yield from self.inspection.refresh_reopened_approval(
                restored.face, restored.approval_version, restored.objects.saved_version,
            )
            if updated:
                return self.inspection.notice
        self.faces.reload()

    def _show_objects(self, objects):
        self.objects = objects
        self.browser.refresh_catalogue()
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
        self.nominal.setVisible(self.stage is MeasureStage.BUILD and self.assembly.owner is not None
                                and self.assembly.draft is None and not self.window.files.read_only)
        description = self.assembly.describe_object()
        self.nominal.setToolTip(description)
