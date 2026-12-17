"""Route inspection choices to the saved face and refit only after a deliberate edit."""

from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import partial

import numpy as np

from cloudet.data.files import FileVersion
from cloudet.data.object_storage import objects_version
from cloudet.data.rules import RuleValues
from cloudet.gui.common.action_menu import action_menu
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobAccess, JobPurpose, RequestOptions
from cloudet.gui.common.face_regions import face_regions
from cloudet.gui.common.scene_content import LabelledPoint
from cloudet.gui.measure.face_marks import FaceScene
from cloudet.gui.measure.inspection_edits import InspectionEdits
from cloudet.gui.measure.inspection_geometry import patch_scene
from cloudet.gui.measure.inspection_panel import InspectionPanel, issue_detail, issue_status
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.compute_backend import with_measure_compute_backend
from cloudet.measure.face_inputs import FitCatalogue
from cloudet.measure.inspection import InspectionIssue, InspectionResult, IssueKind, inspect_faces
from cloudet.measure.measure_records import RecordedSurvey


@dataclass(frozen=True)
class InspectionTarget:
    """A face, its fitted result and the finding or part the operator chose."""

    face: str | None
    record: RecordedSurvey | None
    issue: InspectionIssue | None = None
    part_selected: bool = False


@dataclass(frozen=True)
class _InspectionInputs:
    record: RecordedSurvey
    rules: RuleValues
    version: FileVersion | None
    catalogue: FitCatalogue | None = None


class _InspectionPhase(Enum):
    EMPTY = auto()
    PENDING = auto()
    READY = auto()
    FAILED = auto()


def _adopted_finding(issue, issues):
    return issue is not None and any(candidate is issue for candidate in issues)


class InspectionView:
    """Show the issue list and track the face or part selected for inspection."""

    def __init__(self, page):
        self.page = page
        self.window = page.window
        self.target = InspectionTarget(None, None)
        self.issues = ()
        self.result = InspectionResult()
        self.shown_inputs = None
        self.approved = frozenset()
        self.previous_issues = None
        self.phase = _InspectionPhase.EMPTY
        self.notice = ""
        self.record = None
        self.edits = InspectionEdits(self)
        self.panel = InspectionPanel(self.choose, self.commands, lambda: page.choose_stage(MeasureStage.BUILD),
                                     page.faces.card, self.guard(self.refresh))
        self.reads = self.window.job_queue.latest(
            JobPurpose.REQUEST, self._calculate, self._adopt, options=RequestOptions(
                access=JobAccess.PROJECT_RECORDS,
                current=self._current,
                label=lambda _request: "Inspecting the measured faces",
            ),
        )

    @property
    def ready(self):
        """Whether the findings were calculated for the displayed record."""
        return self.phase is _InspectionPhase.READY

    @property
    def updating(self):
        """Whether the findings are currently being read or edited."""
        return self.phase is _InspectionPhase.PENDING

    def guard(self, action):
        """Run a menu or button command in the Measure workspace."""
        return lambda: self.window.guard(action, workspace="measure")

    def watch_solution_change(self):
        """Remember which findings were already shown for the previous solution."""
        self.previous_issues = {issue.key for issue in self.issues}

    def refresh(self, *, retain=False, checking_found=False):
        """Review a current result or clear obsolete issues while its fit is being read."""
        project = self.window.project_state
        view = project.view
        displayed = None if retain else self.page.faces.displayed_fit
        record = displayed.record if displayed is not None else None
        catalogue = displayed.catalogue if displayed is not None else None
        version = objects_version(view.root) if record is not None and catalogue is None else None
        inputs = None if record is None else _InspectionInputs(record, view.settings.rules, version, catalogue)
        if record is not None and record.is_current and self.ready and inputs == self.shown_inputs:
            self.record = record
            self.target = replace(self.target, record=record)
            return
        self.window.status_line.clear_owned(self)
        self.record = record
        self.target = InspectionTarget(self.page.selected_face, record)
        if retain:
            self.reads.cancel(stop_running=True)
            self.show_pending(self.issues)
            return
        if record is None or not record.is_current:
            self.reads.cancel(stop_running=True)
            self.show_result(InspectionResult())
            return
        if checking_found:
            self.show_pending(self.issues, "Checking the found faces…")
        else:
            self.show_pending(self.issues)
        request = project.request("inspection", (view.root, inputs, displayed))
        self.reads.request(request)

    def _calculate(self, request):
        root, inputs, _ = request.selection
        return with_measure_compute_backend(self.window.preferences.compute_backend, lambda job: inspect_faces(
            root, inputs.record, inputs.rules, cancelled=job.cancelled, catalogue=inputs.catalogue,
        ))

    def _current(self, request):
        root, inputs, displayed = request.selection
        return (self.window.project_state.accepts(request) and inputs.record is self.record
                and displayed is self.page.faces.displayed_fit
                and (inputs.catalogue is not None or objects_version(root) == inputs.version))

    def _adopt(self, request, worker):
        if worker.error is not None:
            self._show_read_failure(worker.error)
        else:
            self.shown_inputs = request.selection[1]
            result = worker.result
            earlier, self.previous_issues = self.previous_issues, None
            new = None if earlier is None else next((issue for issue in result.issues if issue.key not in earlier), None)
            self.show_result(result)
            if new is not None:
                self.page.choose_stage(MeasureStage.INSPECT)
                self.panel.select_issue(new.key, notify=True)

    def _show_read_failure(self, error):
        message = f"Could not inspect the faces: {error}"
        self.shown_inputs = None
        self.window.status(message, workspace="measure")
        self.show_result(InspectionResult(), failure=message)

    def show_result(self, result, *, failure=""):
        """Adopt the current inspection and keep its selection visible."""
        self.result = result
        self.issues = result.issues
        self.approved = result.approved
        self.notice = failure
        self.phase = (_InspectionPhase.FAILED if failure else _InspectionPhase.READY
                      if self.record is not None and self.record.is_current else _InspectionPhase.EMPTY)
        self.panel.issues.setEnabled(True)
        if self.page.stage is MeasureStage.INSPECT:
            chosen = self._show_issues(self.issues)
            if chosen is None:
                self.select_face(self.page.selected_face)
            self.page.update_face_stage()
            return
        self.page.refresh_face_guides()

    def show_pending(self, remaining, text="Updating the list…"):
        """Keep existing findings visible during an update."""
        self.phase = _InspectionPhase.PENDING
        self.notice = text
        self.panel.issues.setEnabled(False)
        if self.page.stage is MeasureStage.INSPECT:
            self._show_issues(remaining, pending=True)
        self.panel.show_details(self.notice)
        self.page.update_face_stage()

    def enter(self):
        """Show the current issue list after the operator chooses Inspect."""
        self._show_issues(self.issues)
        self.show_actions()
        self._announce_finding()

    def dismiss_finding_status(self):
        """Remove the finding message when the operator leaves Inspect."""
        self.window.status_line.clear_owned(self)

    def _show_issues(self, issues, *, pending=False):
        flagged = {face for issue in issues for face in issue.faces}
        faces = self.record.body["faces"] if self.record is not None else {}
        checked = sum(details.get("plane") is not None and face not in flagged for face, details in faces.items())
        return self.panel.show_issues(issues, self.page.face_name, selected_face=self.page.selected_face,
                                      checked=None if pending or not self.ready else checked)

    def choose(self, issue):
        """Open a finding and synchronise its face with the residual panes."""
        if issue is None:
            face = self.page.selected_face
        else:
            face = None if issue.kind is IssueKind.REPEATED else issue.faces[0]
        self.target = InspectionTarget(face, self.record, issue)
        if face != self.page.selected_face:
            if face is None:
                self.page.browser.clear_catalogue_choice()
            else:
                self.page.browser.choose_face(face)
        else:
            self.focus_found_source()
        self.show_actions()
        self._announce_finding()
        self.page.refresh_face_guides()

    def focus_found_source(self):
        """Carry a selected scan finding into the Review legend and the scene."""
        issue = self.target.issue
        if (self.page.stage is MeasureStage.INSPECT and self.target.face is not None
                and issue is not None and issue.scan is not None):
            self.page.faces.review.focus_scan(issue.scan)

    def select_face(self, face):
        """Use the finding belonging to the newly selected face, if there is one."""
        current = self.target
        issue = current.issue if _adopted_finding(current.issue, self.issues) else None
        if current.face == face and current.record is self.record and issue is not None:
            self.show_actions()
            return
        if issue is None or issue.kind is not IssueKind.REPEATED or face not in issue.faces:
            issue = next((item for item in self.issues if item.faces == (face,)), None)
        self.target = InspectionTarget(face, self.record, issue)
        self.panel.select_issue(issue.key if issue is not None else None)
        self.show_actions()
        self._announce_finding()

    def _face_finding(self):
        face, issue = self.target.face, self.target.issue
        if face is None or issue is None or issue.kind is not IssueKind.REPEATED:
            return issue
        return next((item for item in self.result.individual or () if item.kind is IssueKind.SCAN
                     and item.scan == issue.scan and item.faces == (face,)), issue)

    def _announce_finding(self):
        if self.page.stage is MeasureStage.INSPECT and self.ready and self.target.issue is not None:
            message = issue_status(self._face_finding(), self.target.face, self.record, self.page.face_name)
            self.window.show_owned_status(self, message, workspace="measure")
        else:
            self.window.status_line.clear_owned(self)

    def require_target(self, target):
        """Check that an operation still refers to the measured face on display."""
        if (target is None
                or target.record != self.record or target.record is None
                or not target.record.is_current or target.face is None or target.face != self.page.selected_face
                or (target.issue is not None and (target is not self.target or not self.ready
                    or not _adopted_finding(target.issue, self.issues) or target.face not in target.issue.faces))):
            raise UserError("The inspected face or its measured result has changed. Choose it again.")
        return target

    def show_actions(self):
        """Show the reason for the focused finding or the next stage."""
        if self.updating or self.phase is _InspectionPhase.FAILED:
            self.panel.show_details(self.notice, failed=self.phase is _InspectionPhase.FAILED)
            return
        issue = self.target.issue
        record = self.record
        done = False
        if issue is None or record is None or not record.is_current:
            if record is None or not record.is_current:
                text = "No measured faces."
            elif self.issues:
                text = "No finding selected."
            else:
                remaining = self.page.face_search.missing_face_count()
                text = f"{remaining} faces still not found." if remaining else "All measured faces checked."
                done = True
        else:
            text = issue_detail(self._face_finding(), self.page.face_name, individual=self.result.individual or ())
        self.panel.show_details(text, selected=issue is not None, done=done)

    def commands(self, *, include_part=True):
        """Offer inspection commands for the current finding and indicated part."""
        target = self.target
        issue = target.issue
        if (issue is None or not self.panel.issues.isEnabled() or target.record is None
                or not target.record.is_current):
            return ()
        commands = []
        if issue.scan is not None:
            commands.append(("Open in Register", self.guard(partial(self.page.open_scan_review, issue.scan))))
        if self.window.files.read_only or not self.ready or issue.kind is IssueKind.REPEATED:
            return tuple(commands)
        commands.append(("Looks right", self.guard(partial(self.edits.accept, target)), "Approve this finding."))
        if issue.kind is IssueKind.SCAN:
            commands.append(("Exclude from this face", self.guard(partial(self.edits.exclude_selected_scan, target))))
        if include_part and target.part_selected:
            commands.append(("Exclude this part", self.guard(partial(self.edits.exclude_selected_part, target))))
            if issue.kind is IssueKind.SPLIT:
                commands.append(("Make a separate face", self.guard(partial(self.edits.split, target))))
        return tuple(commands)

    def scene_menu(self, item, position):
        """Handle right-click on a measured face or the highlighted part in 3D."""
        if self.page.stage is not MeasureStage.INSPECT or item.kind not in (SceneItemKind.FACE, SceneItemKind.INSPECTION_PART):
            return
        if item.identity != self.page.selected_face:
            self.page.browser.choose_face(item.identity)
        if item.kind is SceneItemKind.INSPECTION_PART:
            self.choose_part(item.identity)
        commands = self.panel.menu_commands(include_part=item.kind is SceneItemKind.INSPECTION_PART)
        if commands:
            action_menu(self.window.view3d.plotter, position, commands)

    def scene(self, to_display, shown_scans):
        """Show the selected finding's saved scan coverage or measured patch."""
        issue = self.target.issue
        if self.page.stage is not MeasureStage.INSPECT or issue is None or self.record is None:
            return FaceScene()
        if issue.kind is IssueKind.REPEATED and issue.scan in shown_scans:
            return self._scan_footprints(issue, to_display)
        return self._patch_marks(issue, to_display) if issue.patch is not None else FaceScene()

    def _scan_footprints(self, issue, to_display):
        colour = self.page.viewport.placed.colour(issue.scan)
        strokes, meshes, labels, targets = [], [], [], []
        for face in issue.faces:
            record = self.record.body["faces"].get(face, {})
            outlines = [source["outline_xyz_mm"] for source in record.get("sources", ())
                        if source.get("scan") == issue.scan and "outline_xyz_mm" in source]
            if not outlines:
                continue
            key = ("inspection scan", face, issue.scan)
            title = f"{issue.scan} · {self.page.face_name(face)}"
            target = SceneItem(SceneItemKind.FACE, face)
            selected = self.target.face in (None, face)
            drawn, fills, clicks = face_regions(key, target, title, outlines, colour, selected, to_display, fitted=True)
            strokes.extend(drawn)
            meshes.extend(fills)
            targets.extend(clicks)
            centre = to_display(np.asarray(outlines[0]).mean(axis=0))
            labels.append(LabelledPoint(key, centre, colour, issue.scan, symbol="label", front=True))
        return FaceScene(strokes=tuple(strokes), points=tuple(labels), meshes=tuple(meshes), targets=tuple(targets))

    def _patch_marks(self, issue, to_display):
        fitted = self.record.face(issue.faces[0])
        frame = fitted.selection_frame if fitted is not None else None
        if frame is None:
            return FaceScene()
        target = SceneItem(SceneItemKind.INSPECTION_PART, issue.faces[0])
        return patch_scene(target, issue.patch, frame, to_display)

    def choose_part(self, face):
        """Enable the part action only after its surface was indicated in 3D."""
        issue = self.target.issue
        if issue is not None and self.target.face == face and issue.faces == (face,) and issue.patch is not None:
            self.target = replace(self.target, part_selected=True)
            self.show_actions()

    def show_approval(self, target, rules, saved_version):
        """Publish the saved approval without re-reading the existing fit."""
        self.shown_inputs = _InspectionInputs(target.record, rules, saved_version)
        self.show_result(self.result.with_approval(target.face, rules.inspect_scan_faces))
        if not self.issues:
            self.page.browser.clear_catalogue_choice()

    def refresh_reopened_approval(self, identity, previous_version, saved_version):
        """Recheck the unapproved face while retaining the other findings."""
        view = self.window.project_state.view
        record, rules = self.record, view.settings.rules
        if not self.ready or self.shown_inputs != _InspectionInputs(record, rules, previous_version):
            return False
        try:
            review = yield partial(inspect_faces, view.root, record, rules, only=identity, cancelled=lambda: self.window.closed)
        except (OSError, ValueError, KeyError) as error:
            self._show_read_failure(error)
            return True
        if self.record is not record or self.page.objects.saved_version != saved_version:
            return False
        self.shown_inputs = _InspectionInputs(record, rules, saved_version)
        order = tuple(face.id for _, face in self.page.objects.faces())
        self.show_result(self.result.with_face_review(identity, review, rules.inspect_scan_faces, face_order=order))
        return True
