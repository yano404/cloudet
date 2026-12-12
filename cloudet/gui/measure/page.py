"""Connect Measure's Browser, result panes and shared placed view."""

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from cloudet.core.se3 import make_transform
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_object_listing, objects_version, validate_object_attachments
from cloudet.data.pose_files import lone_scan
from cloudet.gui.common.frame import PANE_TITLES
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobPurpose
from cloudet.gui.common.scene_content import (
    CameraFit, CloudMark, LabelledPoint, PHOTO_MARK_COLOUR, SELECTED_PHOTO_MARK_COLOUR, SceneContent,
)
from cloudet.gui.measure.browser import MeasureBrowser, face_sources_text
from cloudet.gui.measure.build_operations import BuildOperations
from cloudet.gui.measure.face_details import FaceDetails
from cloudet.gui.measure.face_marks import SCAN_CONTEXT_COLOUR, face_marks
from cloudet.gui.measure.face_search import FaceSearch
from cloudet.gui.measure.inspection_operations import InspectionOperations
from cloudet.gui.measure.next_pick import NextPick
from cloudet.gui.measure.object_operations import ObjectOperations
from cloudet.gui.measure.pick_operations import PickOperations
from cloudet.gui.measure.pick_settings import PickSettings
from cloudet.gui.measure.stages import MeasureStage, MeasureStages
from cloudet.gui.measure.view_coordinates import ViewCoordinates


REVIEW_POINT_SIZE = 4  # Show coverage without obscuring the surrounding scan.
REVIEW_CONTEXT_COLOUR = "#dedfe4"  # Keep the unselected cloud as context for the measured region.

class MeasurePage(QWidget):
    """Present the recorded faces and the scans that support them."""

    def __init__(self, window, placed):
        super().__init__()
        self.window = window
        self.placed = placed
        self.objects = Objects()
        self._object_listing = None
        self.coordinates = ViewCoordinates(window.view3d, self._redraw_coordinates)
        self.selected_face = None
        self.previous_solution_name = None
        self.mark_guide = None
        self.stage = MeasureStage.FACES
        self.settings = PickSettings(window, lambda: self.inspection.refresh(self.faces.record))
        self.browser = MeasureBrowser(self.settings, placed.colour, self.select, self.source_order)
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
        self.inspection = InspectionOperations(self)
        self.browser.mount_inspection(self.inspection.panel)
        queue = window.job_queue
        self.object_reads = queue.latest(
            JobPurpose.REQUEST, lambda request: lambda _cancelled: load_object_listing(request.selection[0]),
            self._show_object_listing, current=self._objects_current,
        )
        self.attachment_reads = queue.latest(
            JobPurpose.REQUEST, lambda request: lambda cancelled: validate_object_attachments(
                request.selection[0], cancelled=cancelled),
            self._attachments_read, current=self._objects_current,
        )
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
        layout.addWidget(self.add_mark_plane)
        self.solution_notice = QLabel()
        self.solution_notice.setTextFormat(Qt.PlainText)
        self.solution_notice.setObjectName("card")
        self.solution_notice.setWordWrap(True)
        self.solution_notice.hide()
        layout.addWidget(self.solution_notice)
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
        self.faces.prepare_reload()
        self._read_objects()
        self.settings.load(view.settings)
        self._show_scans(view)
        self.face_search.refresh()
        self.choose_stage(self.stage)

    def _read_objects(self):
        project = self.window.project_state
        root = project.view.root
        self.browser.show_notice("")
        # A return to the same project must not reuse a cancelled attachment check.
        self.object_reads.request(project.request("measure objects", (root, object()), self._objects_version()))

    def _objects_version(self):
        view = self.window.project_state.view
        return view.input_revision, objects_version(view.root)

    def require_object_listing(self):
        """Return the adopted record version or let its replacement finish first."""
        listing = self._object_listing
        if listing is not None and self.window.job_queue.accepts(listing, self._objects_version):
            return listing.versions[1]
        if self.object_reads.wanted is None:
            self._read_objects()
        raise UserError("The object list is being read again. Wait for it to update, then try again.")

    def _objects_current(self, request):
        return self.window.workspace == "measure" and self.window.project_state.accepts(request)

    def _show_object_listing(self, request, worker):
        if request.versions != self._objects_version():
            self._read_objects()
            return
        if worker.error is not None:
            self._object_read_error(worker.error)
            self.faces.reload()
            return
        self._object_listing = request
        self._show_objects(worker.result or Objects())
        project = self.window.project_state
        self.attachment_reads.request(project.request("measure Pick files", request.selection, request.versions))

    def _attachments_read(self, request, worker):
        if request.versions != self._objects_version():
            self._read_objects()
            return
        if worker.error is not None:
            self._object_read_error(worker.error)
        self.faces.reload()

    def _object_read_error(self, error):
        if not isinstance(error, (OSError, ValueError, KeyError)):
            raise error
        self._cancel_object_reads()
        self._object_listing = None
        self._show_objects(Objects())
        self.browser.show_notice(f"Could not read objects: {error}")

    def _cancel_object_reads(self):
        self.object_reads.cancel()
        self.attachment_reads.cancel(stop_running=True)

    def leave(self):
        """Stop adopting read results when another workspace takes over."""
        self.placed.pause_loading()
        self._cancel_object_reads()
        self.faces.cancel_pending_reads()
        self.assembly.cancel_pending_reads()

    def show_solution_notice(self, message):
        """Keep the result of an adjustment change alongside the measured face."""
        self.solution_notice.setText("SOLUTION CHANGED\n" + message if message else "")
        self.solution_notice.setVisible(bool(message))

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

    def show_review_marks(self, residuals, source, selected_point):
        """Display the selected source using the shared view and residual plot."""
        clouds, labels, photo_marks = [], [], []
        region = None
        if residuals is not None and source is not None and source.scan is not None:
            points = residuals.scan_points.get(source.index)
            if points is not None:
                colour = self.placed.colour(source.scan)
                clouds.append(CloudMark(source.index, self.coordinates.points(points.xyz), colour, REVIEW_POINT_SIZE,
                                        front=True))
                region = points, colour
        elif residuals is not None:
            names = [point.name for point in source.comparison.points] if source is not None else []
            if selected_point is not None and selected_point not in names:
                names.append(selected_point)
            for name in names:
                points = residuals.photo_points.get(name)
                if points is not None:
                    selected = name == selected_point
                    colour = SELECTED_PHOTO_MARK_COLOUR if selected else PHOTO_MARK_COLOUR
                    labels.append(LabelledPoint(name, self.coordinates.points(points.xyz[0]), colour, name if selected else "",
                                                size=7 if selected else 4, symbol="circle", front=True))
                    photo_marks.append((points.uv[0], colour))
        self.faces.residuals.highlight_points(region, photo_marks)
        content = self.placed.content
        if content is not None and (clouds or labels or content.clouds or content.points):
            context = REVIEW_CONTEXT_COLOUR if clouds or labels else SCAN_CONTEXT_COLOUR
            update = replace(content, clouds=tuple(clouds), points=tuple(labels), fit=CameraFit.KEEP,
                             uniform_scan_colour=context)
            self.placed.restyle(self._with_face_marks(update, self.faces.record))

    def _show_scans(self, view):
        poses = self.survey_poses()
        fixed = not view.transforms and bool(poses)
        placed = tuple(scan for scan in view.scans if scan.id in poses)
        visible = tuple(scan.id for scan in placed if self.window.position_visibility.includes(scan.position_key))
        label = "scans shown: all" if visible and len(placed) == len(visible) else f"scans shown: {len(visible)}"
        fit = CameraFit.SCENE if self.placed.content is None else CameraFit.KEEP
        prefix = "scan's own axes · " if fixed else "registered · "
        transforms = None
        if self.coordinates.frame is not None:
            prefix = "display axes · "
            transforms = self.coordinates.frame.place_transforms(poses)
        content = SceneContent(scans=visible, label=label, scan_opacity=1.0, fit=fit,
                               own_axes=fixed and transforms is None, transforms=transforms, caption_prefix=prefix,
                               uniform_scan_colour=SCAN_CONTEXT_COLOUR)
        self.placed.show_focus(self._with_face_marks(content, self.faces.record))

    def _with_face_marks(self, content, record):
        marks = face_marks(self.objects, record, self.face_search, content.scans, self.selected_face,
                           self.coordinates.points, only=self.edits.only_face)
        mark_keys = {"face", "quantity", "export", "operand"}
        rest = tuple(point for point in content.points if point.key is not None
                     and (not isinstance(point.key, tuple) or point.key[0] not in mark_keys))
        outlines, targets = self.inspection.patch_marks(self.coordinates.points)
        built = self.assembly.scene(self.coordinates.points)
        draft = self.assembly.draft
        face_targets = marks.targets if draft is None or "plane" in draft.possible_kinds() else ()
        targets = (*face_targets, *targets, *built.targets)
        return replace(content, strokes=(*marks.strokes, *outlines, *built.strokes),
                       points=(*rest, *marks.points, *built.points), meshes=(*marks.meshes, *built.meshes),
                       arrows=tuple(built.arrows), targets=targets, on_pick=self.choose_scene_item if targets else None)

    def choose_scene_item(self, identity):
        """Route a deliberate click to the stage's selected geometry."""
        if not isinstance(identity, tuple):
            if self.edits.finish_move(identity):
                return
            current = self.selected_face
            self.browser.choose_face(identity)
            if current == identity:
                self.assembly.choose_face(identity)
            return
        kind, *key = identity
        if kind == "quantity":
            self.assembly.choose_quantity(*key)
        elif kind == "export":
            self.assembly.toggle_export(*key)
        elif kind == "inspect part":
            self.inspection.choose_part(*key)
        else:
            self._choose_mark_guide(tuple(key))

    def _choose_mark_guide(self, key):
        if self.stage is not MeasureStage.FACES:
            return
        self.mark_guide = next((guide for guide in self.face_search.guides.marks if guide.key == key), None)
        self.add_mark_plane.setVisible(self.mark_guide is not None and self.selected_face is not None)
        self.add_mark_plane.setEnabled(not self.window.files.read_only)
        if self.mark_guide is not None:
            self.window.status(f"Mark plane {self.mark_guide.title} on {self.mark_guide.scan} selected.", workspace="measure")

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
        if self.faces.selection is not None:
            self.faces.select(*self.faces.selection)
        self.faces.card.setVisible(stage is MeasureStage.INSPECT and self.selected_face is not None)
        self._update_nominal()
        self.refresh_face_guides()

    def unfound_faces(self):
        """Count catalogued faces lacking any acquired or manually assigned scan."""
        return sum(not self._face_has_scan(face) for _, face in self.objects.faces())

    def _face_has_scan(self, face):
        acquired = self.face_search.result(face.id)
        return bool(face.sources or (acquired is not None and acquired.sources))

    def update_face_stage(self):
        """Update guidance and counts from the current objects and saved inputs."""
        pairs = self.objects.faces()
        found = len(pairs) - self.unfound_faces()
        self.stages.show_counts(found, len(pairs), len(self.inspection.issues), inspected=self.inspection.ready)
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
        content = self.placed.content
        if content is not None:
            self.placed.restyle(self._with_face_marks(content, record))

    def survey_poses(self):
        """Return placements used by measurement, including a lone unadjusted scan."""
        view = self.window.project_state.view
        if view.transforms:
            return view.transforms
        fixed = lone_scan(view.root, view.scans)
        return {fixed: make_transform()} if fixed else {}

    def focus(self, point):
        """Focus on a point specified in the measured survey coordinates."""
        self.window.view3d.focus_at(self.coordinates.points(point))

    def show_display_axes(self, enabled):
        """Use aligned coordinates when the displayed assembly has a frame."""
        saved = self.faces.record
        frame = saved.body["assembly"].get("frame") if enabled and saved is not None else None
        self.coordinates.use(frame)

    def _redraw_coordinates(self):
        self._show_scans(self.window.project_state.view)
        self.show_review_marks(self.faces.map, *self.faces.review.highlighted())

    def survey_ray(self):
        """Return the shared pointer ray expressed in the saved survey frame."""
        return self.coordinates.survey_ray()

    def run_edit(self, status, steps):
        """Start a saved Measure edit with the shared input guard."""
        self.window.files.require_editable()
        self.window.status_now(status, workspace="measure")
        self.window.run_steps(status, steps, workspace="measure")

    def apply_objects(self, objects, *, refitting=False):
        """Refresh assignments and clear the displayed fit when these inputs will be refitted."""
        self._cancel_object_reads()
        if refitting:
            self.faces.show_record(None)
        self._show_objects(objects)
        self._read_objects()

    def _show_objects(self, objects):
        self.objects = objects
        self.browser.fill(objects)
        self.show_fit_usage(self.faces.record, retained=self.faces.retained)

    def show_fit_usage(self, record, *, retained=None):
        """Mark the assigned sources represented in the current result."""
        self.browser.show_fit_usage(self.objects, record)
        self.assembly.show_record(record, retained=retained)
        self.refresh_face_guides()
        self._update_nominal()

    def face_name(self, identity):
        """Describe the face in its object's scope."""
        face, owner = self.objects.face(identity), self.objects.owner(identity)
        return f"{owner.name} › {face.name}" if owner is not None else face.name

    def source_order(self, scan, label):
        """Put scan sources in catalogue order and photogrammetry last."""
        catalogue = self.window.project_state.view.scans.scans
        rank = next((index for index, entry in enumerate(catalogue) if entry.id == scan), len(catalogue))
        return scan is None, rank, scan or "", label

    def select(self, selection):
        """Describe the object, face or source selected in the Browser."""
        self.mark_guide = None
        self.add_mark_plane.hide()
        self.edits.select(selection)
        text = ""
        face = None
        owner_id = None
        title = ""
        if selection:
            kind, *key = selection
            if kind == "object":
                owner = self.objects.object(key[0])
                text = owner.name
                owner_id = owner.id
            elif kind == "unassigned":
                text = "Unassigned"
            else:
                face = self.objects.face(key[0])
                owner = self.objects.owner(face.id)
                owner_id = owner.id if owner is not None else None
                title = self.face_name(face.id)
                text = f"{title}\n{face_sources_text(face)}"
                if kind == "source":
                    index = key[1].index_in(face.sources)
                    if index is not None:
                        text += "\n" + face.sources[index].label()
        self.browser.show_card(text.partition("\n")[0])
        self.selection.setText(text)
        self.selection.setVisible(bool(text) and face is None)
        self.assembly.select_object(owner_id)
        self._update_nominal()
        previous = self.selected_face
        self.selected_face = face.id if face is not None else None
        if self.selected_face is not None and self.selected_face != previous:
            self.assembly.choose_face(self.selected_face)
        acquisition = self.face_search.result(face.id) if face is not None else None
        if self.selected_face != previous and acquisition is not None and acquisition.sticker_names:
            names = ", ".join(acquisition.sticker_names)
            self.window.status(f"{title}: Mark plane linked by paired stickers ({names}).", workspace="measure")
        self.next_pick.show_destination(title)
        self.inspection.select_face(self.selected_face)
        self.faces.select(face, title)
        self.faces.card.setVisible(self.stage is MeasureStage.INSPECT and face is not None)
        self.refresh_face_guides()

    def _update_nominal(self):
        self.nominal.setVisible(self.stage is MeasureStage.BUILD and self.assembly.owner is not None and not self.window.files.read_only)
        description = self.assembly.describe_object()
        if description:
            self.selection.setText(description)
