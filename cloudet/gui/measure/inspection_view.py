"""Route inspection choices to the saved face and refit only after a deliberate edit."""

from dataclasses import dataclass, replace

import numpy as np

from cloudet.data.object_storage import objects_version
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobAccess, JobPurpose, RequestOptions
from cloudet.gui.common.scene_content import PickTarget, Stroke
from cloudet.gui.measure.inspection_edits import InspectionEdits
from cloudet.gui.measure.inspection_panel import InspectionPanel, issue_detail
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.inspection import InspectionIssue, InspectionResult, IssueKind, inspect_faces
from cloudet.measure.measure_records import RecordedSurvey


PART_COLOUR = "#a84d12"  # The part identified separately from the rest of a face.
PART_OUTLINE_WIDTH = 3  # Screen pixels.


@dataclass(frozen=True)
class InspectionTarget:
    """A face, its fitted result and the finding or part the operator chose."""

    face: str | None
    record: RecordedSurvey | None
    issue: InspectionIssue | None = None
    part_selected: bool = False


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
        self.ready = False
        self.updating_text = ""
        self.record = None
        self.edits = InspectionEdits(self)
        self.panel = InspectionPanel(self.choose, (
            ("exclude", "Exclude from this face", self.guard(self.edits.exclude_selected_scan)),
            ("register", "Open in Register", self.guard(self.edits.open_scan)),
            ("accept", "Looks right", self.guard(self.edits.accept)),
            ("part", "Exclude this part", self.guard(self.edits.exclude_selected_part)),
            ("split", "Make a separate face", self.guard(self.edits.split)),
            ("undo", "Undo", self.guard(self.edits.undo)),
            ("build", "Go to Build", lambda: page.choose_stage(MeasureStage.BUILD)),
        ))
        self.reads = self.window.job_queue.latest(
            JobPurpose.REQUEST, self._calculate, self._adopt, options=RequestOptions(
                access=JobAccess.PROJECT_RECORDS,
                current=self._current,
                label=lambda _request: "Inspecting the measured faces",
            ),
        )

    def guard(self, action):
        """Run a menu or button command in the Measure workspace."""
        return lambda: self.window.guard(action, workspace="measure")

    def watch_solution_change(self):
        """Remember which findings were already shown for the previous solution."""
        self.previous_issues = {issue.key for issue in self.issues}

    def refresh(self, record, *, retain=False, checking_found=False):
        """Review a current result or clear obsolete issues while its fit is being read."""
        project = self.window.project_state
        view = project.view
        inputs = (record, view.settings.rules, objects_version(view.root)) if record is not None else None
        if record is not None and record.is_current and self.ready and inputs == self.shown_inputs:
            return
        self.record = record
        self.target = InspectionTarget(self.page.selected_face, record)
        self.ready = False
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
        request = project.request("inspection", (view.root, *inputs))
        self.reads.request(request)

    def _calculate(self, request):
        root, record, rules, _ = request.selection
        return lambda job: inspect_faces(root, record, rules, cancelled=job.cancelled)

    def _current(self, request):
        return (self.window.project_state.accepts(request) and request.selection[1] is self.record
                and objects_version(request.selection[0]) == request.selection[3])

    def _adopt(self, request, worker):
        if worker.error is not None:
            self.window.status(f"Could not inspect the faces: {worker.error}", workspace="measure")
            self.show_result(InspectionResult())
        else:
            self.ready = True
            self.shown_inputs = request.selection[1:]
            result = worker.result
            earlier, self.previous_issues = self.previous_issues, None
            new = None if earlier is None else next((issue for issue in result.issues if issue.key not in earlier), None)
            self.show_result(result)
            if new is not None:
                self.page.choose_stage(MeasureStage.INSPECT)
                self.panel.select_issue(new.key, notify=True)

    def show_result(self, result):
        """Adopt the current inspection and keep its selection visible."""
        self.result = result
        self.issues = result.issues
        self.approved = result.approved
        self.updating_text = ""
        self.panel.issues.setEnabled(True)
        if self.page.stage is MeasureStage.INSPECT:
            chosen = self.panel.show_issues(self.issues, self.page.face_name)
            if chosen is None:
                self.select_face(self.page.selected_face)
            self.page.update_face_stage()
            return
        self.page.refresh_face_guides()

    def show_pending(self, remaining, text="Updating the list…"):
        """Keep existing findings visible during an update."""
        self.updating_text = text
        self.panel.issues.setEnabled(False)
        if self.page.stage is MeasureStage.INSPECT:
            self.panel.show_issues(remaining, self.page.face_name)
        self.panel.show_details(self.updating_text, ())
        self.page.update_face_stage()

    def enter(self):
        """Show the current issue list after the operator chooses Inspect."""
        self.panel.show_issues(self.issues, self.page.face_name)
        self.show_actions()

    def choose(self, issue):
        """Open a finding and synchronise its face with the residual panes."""
        face = self.page.selected_face if issue is None or issue.kind is IssueKind.REPEATED else issue.faces[0]
        self.target = InspectionTarget(face, self.record, issue)
        if face is not None and face != self.page.selected_face:
            self.page.browser.choose_face(face)
        self.show_actions()
        self.page.refresh_face_guides()

    def select_face(self, face):
        """Use the finding belonging to the newly selected face, if there is one."""
        current = self.target
        if current.face == face and current.record is self.record and current.issue is not None:
            self.show_actions()
            return
        issue = next((item for item in self.issues if item.faces == (face,)), None)
        self.target = InspectionTarget(face, self.record, issue)
        self.panel.select_issue(issue.key if issue is not None else None)
        self.show_actions()

    def require_target(self, target):
        """Check that an operation still refers to the measured face on display."""
        if (target is None or (target.issue is not None and target is not self.target)
                or target.record != self.record or target.record is None
                or not target.record.is_current or target.face is None or target.face != self.page.selected_face
                or (target.issue is not None and target.face not in target.issue.faces)):
            raise UserError("The inspected face or its measured result has changed. Choose it again.")
        return target

    def show_actions(self):
        """Keep the actions available only for the chosen type of issue."""
        if not self.panel.issues.isEnabled():
            self.panel.show_details(self.updating_text, ())
            return
        issue = self.target.issue
        record = self.record
        if issue is None or record is None or not record.is_current:
            if record is None or not record.is_current:
                text = "Find or measure a face before inspecting it."
                enabled = set()
            elif self.issues or not self.ready:
                text = "Inspecting the measured faces …" if not self.ready else "Choose a face to inspect."
                enabled = set()
            else:
                remaining = self.page.unfound_faces()
                text = f"{remaining} faces still not found." if remaining else "No faces to inspect."
                enabled = {"build"}
            if self.window.edit_history.latest(("inspection", self.target.face)):
                enabled.add("undo")
        else:
            text = issue_detail(issue, self.page.face_name)
            enabled = {"register"} if issue.kind is IssueKind.REPEATED else {"accept"}
            if issue.kind is IssueKind.SCAN:
                enabled.update(("exclude", "register"))
            if issue.patch is not None:
                text += " Click the outlined part in 3D to work on it."
                if self.target.part_selected:
                    enabled.add("part")
                    if issue.kind is IssueKind.SPLIT:
                        enabled.add("split")
            if self.window.edit_history.latest(("inspection", self.target.face)):
                enabled.add("undo")
        if self.window.files.read_only or not self.ready:
            enabled &= {"register", "build"}
        self.panel.show_details(text, enabled)

    def patch_marks(self, to_display):
        """Outline the affected part of the current face for a deliberate click."""
        issue = self.target.issue
        if self.page.stage is not MeasureStage.INSPECT or issue is None or issue.patch is None or self.record is None:
            return (), ()
        patch = issue.patch
        fitted = self.record.face(issue.faces[0])
        frame = fitted.selection_frame if fitted is not None else None
        if frame is None:
            return (), ()
        horizontal, vertical = np.nonzero(patch.cells)
        lower = np.array([patch.u_edges[horizontal.min()], patch.v_edges[vertical.min()]])
        upper = np.array([patch.u_edges[horizontal.max() + 1], patch.v_edges[vertical.max() + 1]])
        uv = np.array([lower, [upper[0], lower[1]], upper, [lower[0], upper[1]]])
        vertices = to_display(frame.to_world(uv))
        key = ("inspect part", issue.faces[0])
        target = SceneItem(SceneItemKind.INSPECTION_PART, issue.faces[0])
        return ((Stroke(key, vertices, PART_COLOUR, PART_OUTLINE_WIDTH, front=True, closed=True, dashed=True),),
                (PickTarget(target, vertices, connected=True, filled=True, priority=1, tooltip="Part to inspect"),))

    def choose_part(self, face):
        """Enable the part action only after its surface was indicated in 3D."""
        issue = self.target.issue
        if issue is not None and self.target.face == face and issue.faces == (face,) and issue.patch is not None:
            self.target = replace(self.target, part_selected=True)
            self.show_actions()

    def show_approval(self, target, rules, saved_version):
        """Publish the saved approval without re-reading the existing fit."""
        self.shown_inputs = (target.record, rules, saved_version)
        self.show_result(self.result.with_approval(target.face, rules.inspect_scan_faces))
