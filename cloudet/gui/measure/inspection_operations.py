"""Route inspection choices to the saved face and refit only after a deliberate edit."""

from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from cloudet.data.face_decisions import FaceExclusion
from cloudet.data.files import project_writer
from cloudet.data.object_storage import objects_version
from cloudet.gui.common.catalogue_edits import RestoredCatalogue
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobAccess, JobPurpose
from cloudet.gui.common.scene_content import PickTarget, Stroke
from cloudet.gui.measure.inspection_panel import InspectionPanel, issue_detail
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.face_point_rows import rectangle_contains
from cloudet.measure.inspection import InspectionIssue, InspectionResult, IssueKind, inspect_faces
from cloudet.measure.inspection_edits import (
    InspectionChange, accept_face, apply_inspection_edit, exclude_mark, exclude_part, exclude_scan, fit_in_region,
    separate_face,
)
from cloudet.measure.measure_records import RecordedSurvey
from cloudet.measure.survey_workflow import refit_after_edit


PART_COLOUR = "#a84d12"  # The part identified separately from the rest of a face.
PART_OUTLINE_WIDTH = 3  # Screen pixels.


@dataclass(frozen=True)
class InspectionTarget:
    """A face, its fitted result and the finding or part the operator chose."""

    face: str | None
    record: RecordedSurvey | None
    issue: InspectionIssue | None = None
    part_selected: bool = False


class InspectionOperations:
    """Adopt the issue list and edit the currently inspected face."""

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
        self.panel = InspectionPanel(self.choose, (
            ("exclude", "Exclude from this face", self._guard(self.exclude_selected_scan)),
            ("register", "Open in Register", self._guard(self.open_scan)),
            ("accept", "Looks right", self._guard(self.accept)),
            ("part", "Exclude this part", self._guard(self.exclude_selected_part)),
            ("split", "Make a separate face", self._guard(self.split)),
            ("undo", "Undo", self._guard(self.undo)),
            ("build", "Go to Build", lambda: page.choose_stage(MeasureStage.BUILD)),
        ))
        self.reads = self.window.job_queue.latest(
            JobPurpose.REQUEST, self._calculate, self._adopt, access=JobAccess.PROJECT_RECORDS, current=self._current,
            label=lambda _request: "Inspecting the measured faces",
        )

    def _guard(self, action):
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
            self._set_updating(self.issues)
            return
        if record is None or not record.is_current:
            self.reads.cancel(stop_running=True)
            self._show(InspectionResult())
            return
        if checking_found:
            self._set_updating(self.issues, "Checking the found faces…")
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
            self._show(InspectionResult())
        else:
            self.ready = True
            self.shown_inputs = request.selection[1:]
            result = worker.result
            earlier, self.previous_issues = self.previous_issues, None
            new = None if earlier is None else next((issue for issue in result.issues if issue.key not in earlier), None)
            self._show(result)
            if new is not None:
                self.page.choose_stage(MeasureStage.INSPECT)
                self.panel.select_issue(new.key, notify=True)

    def _show(self, result):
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

    def _set_updating(self, remaining, text="Updating the list…"):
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

    def _require_target(self, target):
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

    def source_actions(self, target, selection):
        """Build the legend's context menu for its actual source."""
        actions = []
        if target is not None and not self.window.files.read_only:
            actions.append(("Exclude from this face", self._guard(partial(self.exclude_source, target, selection))))
        if selection.source is not None and selection.source.scan is not None:
            actions.append(("Open in Register", self._guard(partial(self.page.open_scan_review, selection.source.scan))))
        return actions

    def exclude_source(self, target, selection):
        """Exclude the pointed scan contribution or one photo point."""
        target = self._require_target(target)
        if selection.point is not None:
            return self.page.edits.set_photo_use(target.face, selection.point, False, expected_record=target.record)
        source = selection.source
        if source is not None and source.scan is not None:
            value = source.comparison
            reason = FaceExclusion("Excluded in Review", value.difference_mm, value.position_p)
            mark = selection.identity.mark_key
            if mark is not None:
                return self._run(exclude_mark, (mark,), "Mark plane excluded.", target=target)
            return self._run(exclude_scan, (source.scan, reason), "Scan excluded from this face.", target=target)

    def open_scan(self):
        """Ask Register to open the overlap relevant to the scan in the chosen issue."""
        issue = self.target.issue
        if issue is not None and issue.scan is not None:
            self.page.open_scan_review(issue.scan)

    def exclude_selected_scan(self):
        """Keep the reason and measured difference when rejecting a scan."""
        issue = self.target.issue
        if issue is not None and issue.kind is IssueKind.SCAN:
            reason = FaceExclusion(issue.kind.value, issue.difference_mm, issue.p)
            self._run(exclude_scan, (issue.scan, reason), "Scan excluded from this face.")

    def fit_region(self, target, bounds):
        """Replace the fit using the shared residual rectangle."""
        target = self._require_target(target)
        self._run(fit_in_region, (target.record, rectangle_contains(bounds)), "Fit replaced using the region.",
                  target=target)

    def accept(self):
        """Approve this face only for the currently measured inputs."""
        target = self._require_target(self.target)
        if target.issue is None:
            raise UserError("Choose a finding to check.")
        rules = self.window.project_state.view.settings.rules

        def prepare(root, objects_version):
            remaining = tuple(issue for issue in self.issues if issue.key != target.issue.key)
            self._set_updating(remaining)
            return partial(_save_approval, root, target, objects_version)

        self._run_edit(target, "Face approval", "Updating the list…", prepare,
                       approval=partial(self._show_approval, target, rules))

    def _show_approval(self, target, rules, saved_version):
        self.shown_inputs = (target.record, rules, saved_version)
        self._show(self.result.with_approval(target.face, rules.inspect_scan_faces))

    def split(self):
        """Create a sibling from the part clicked in the scene."""
        target = self.target
        if target.part_selected:
            self._run(separate_face, (target.record, target.issue.patch.contains), "Separate face made.",
                      target=target)

    def exclude_selected_part(self):
        """Record the part rejected using the residual patch."""
        target = self.target
        if target.part_selected:
            patch = target.issue.patch
            reason = FaceExclusion(target.issue.kind.value, patch.height_mm)
            self._run(exclude_part, (target.record, patch.contains, reason), "Part excluded.", target=target)

    def can_undo_region(self, identity):
        """Whether this window has an earlier supported fit scope for the face."""
        entry = self.window.edit_history.latest(("inspection", identity))
        return entry is not None and entry.kind is InspectionChange.FIT_SCOPE

    def undo_region(self, target):
        """Restore the preceding fit scope for the current face."""
        if target is not None and self.can_undo_region(target.face):
            self.undo(target)

    def undo(self, target=None):
        """Restore the last inspection choice made for this face in this window."""
        target = self._require_target(self.target if target is None else target)
        entry = self.window.edit_history.latest(("inspection", target.face))
        if entry is not None:
            self.window.edit_history.undo(entry)

    def _run(self, action, args, message, *, target=None):
        target = self._require_target(self.target if target is None else target)

        def prepare(root, objects_version):
            save = partial(action, root, target.face, *args, expected_version=objects_version)
            return partial(_save_inspection, root, target.record, save)

        self._run_edit(target, "Inspection choice", message, prepare)

    def _run_edit(self, target, label, status, prepare, *, approval=None):
        objects_version = self.page.require_object_listing()
        root = self.window.project_state.view.root
        save = prepare(root, objects_version)
        self.page.run_edit(status, self._edit_steps(root, target.face, label, status, save, approval))

    def _register_choice(self, root, identity, result, label):
        if result.undo is not None:
            face = result.face_to_select or identity
            restore = partial(_restore_choice, result.undo)
            self.window.catalogue_edits.remember_choice(label, root, restore, face=face, kind=result.kind)

    def _edit_steps(self, root, identity, label, status, save, approval):
        try:
            result, saved_version = yield save
        except (OSError, KeyError, ValueError) as error:
            if approval is None:
                raise
            self._show(self.result)
            self.window.status(f"Face could not be checked: {error}", workspace="measure")
            return
        self._register_choice(root, identity, result, label)
        if approval is not None:
            approval(saved_version)
        self.page.apply_objects(result.objects, refitting=result.requires_fit)
        if result.face_to_select is not None:
            self.page.browser.choose_face(result.face_to_select)
        if result.requires_fit:
            record = yield partial(refit_after_edit, root)
            self.page.faces.show_record(record)
        elif approval is None:
            self.refresh(self.record)
        self.window.status("Face checked." if approval is not None else status, workspace="measure")


def _save_inspection(root, record, save):
    return apply_inspection_edit(root, record, save), None


def _save_approval(root, target, expected_objects_version):
    with project_writer(root):
        result = accept_face(root, target.face, target.record, expected_version=expected_objects_version)
        return result, objects_version(root)


def _restore_choice(undo, root):
    result = undo(root)
    return RestoredCatalogue(result.objects, result.requires_fit, result.face_to_select)
