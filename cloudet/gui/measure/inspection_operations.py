"""Route inspection choices to the saved face and refit only after a deliberate edit."""

from collections import defaultdict
from functools import partial

import numpy as np

from cloudet.data.face_decisions import FaceExclusion
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobPurpose
from cloudet.gui.common.scene_content import PickTarget, Stroke
from cloudet.gui.measure.inspection_panel import InspectionPanel, issue_detail
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.face_point_rows import rectangle_contains
from cloudet.measure.inspection import InspectionResult, IssueKind, inspect_faces
from cloudet.measure.inspection_edits import (
    accept_face, change_inspection, exclude_mark, exclude_part, exclude_scan, fit_in_region, separate_face,
)
from cloudet.measure.survey_workflow import refit_after_edit


PART_COLOUR = "#a84d12"  # The part identified separately from the rest of a face.
PART_OUTLINE_WIDTH = 3  # Screen pixels.


class InspectionOperations:
    """Adopt the issue list and edit the currently inspected face."""

    def __init__(self, page):
        self.page = page
        self.window = page.window
        self.issue = None
        self.issues = ()
        self.approved = frozenset()
        self.ready = False
        self.part = None
        self.history = defaultdict(list)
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
            JobPurpose.REQUEST, self._calculate, self._adopt, current=self._current,
            label=lambda _request: "Inspecting the measured faces",
        )

    def _guard(self, action):
        return lambda: self.window.guard(action, workspace="measure")

    def refresh(self, record):
        """Review a current result or clear obsolete issues while its fit is being read."""
        self.record = record
        self.ready = False
        if record is None or not record.is_current:
            self.reads.cancel(stop_running=True)
            self._show(InspectionResult())
            return
        project = self.window.project_state
        request = project.request("inspection", (project.view.root, record, project.view.settings.rules))
        self.reads.request(request)

    def _calculate(self, request):
        root, record, rules = request.selection
        return lambda cancelled: inspect_faces(root, record, rules, cancelled=cancelled)

    def _current(self, request):
        return self.window.project_state.accepts(request) and request.selection[1] is self.record

    def _adopt(self, _request, worker):
        if worker.error is not None:
            self.window.status(f"Could not inspect the faces: {worker.error}", workspace="measure")
            self._show(InspectionResult())
        else:
            self.ready = True
            self._show(worker.result)

    def _show(self, result):
        self.issues = result.issues
        self.approved = result.approved
        if self.page.stage is MeasureStage.INSPECT:
            chosen = self.panel.show_issues(self.issues, self.page.face_name)
            if chosen is None:
                self.choose(None)
            return
        self.page.refresh_face_guides()

    def enter(self):
        """Show the current issue list after the operator chooses Inspect."""
        self.panel.show_issues(self.issues, self.page.face_name)
        self.show_actions()

    def choose(self, issue):
        """Open one issue and synchronise its face with the residual panes."""
        self.issue, self.part = issue, None
        if issue is not None and issue.kind is not IssueKind.REPEATED:
            self.page.browser.choose_face(issue.faces[0])
        self.show_actions()
        self.page.refresh_face_guides()

    def show_actions(self):
        """Keep the actions available only for the chosen type of issue."""
        issue = self.issue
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
            if self.page.selected_face in self.history:
                enabled.add("undo")
        else:
            text = issue_detail(issue, self.page.face_name)
            enabled = {"register"} if issue.kind is IssueKind.REPEATED else {"accept"}
            if issue.kind is IssueKind.SCAN:
                enabled.update(("exclude", "register"))
            if issue.patch is not None:
                text += " Click the outlined part in 3D to work on it."
                if self.part is issue.patch:
                    enabled.add("part")
                    if issue.kind is IssueKind.SPLIT:
                        enabled.add("split")
            if self.history.get(self.page.selected_face):
                enabled.add("undo")
        if self.window.files.read_only or not self.ready:
            enabled &= {"register", "build"}
        self.panel.show_details(text, enabled)

    def patch_marks(self, to_display):
        """Outline the affected part of the current face for a deliberate click."""
        issue = self.issue
        if self.page.stage is not MeasureStage.INSPECT or issue is None or issue.patch is None or self.record is None:
            return (), ()
        patch = issue.patch
        fitted = self.record.face(issue.faces[0])
        if fitted is None or fitted.chart is None:
            return (), ()
        horizontal, vertical = np.nonzero(patch.cells)
        lower = np.array([patch.u_edges[horizontal.min()], patch.v_edges[vertical.min()]])
        upper = np.array([patch.u_edges[horizontal.max() + 1], patch.v_edges[vertical.max() + 1]])
        uv = np.array([lower, [upper[0], lower[1]], upper, [lower[0], upper[1]]])
        vertices = to_display(fitted.chart.origin + uv @ fitted.chart.axes.T)
        key = ("inspect part", issue.faces[0])
        return ((Stroke(key, vertices, PART_COLOUR, PART_OUTLINE_WIDTH, front=True, closed=True, dashed=True),),
                (PickTarget(key, vertices, connected=True, filled=True, priority=1, tooltip="Part to inspect"),))

    def choose_part(self, face):
        """Enable the part action only after its surface was indicated in 3D."""
        if self.issue is not None and self.issue.faces == (face,):
            self.part = self.issue.patch
            self.show_actions()

    def source_actions(self, selection):
        """Build the legend's context menu for its actual source."""
        actions = []
        if not self.window.files.read_only:
            actions.append(("Exclude from this face", self._guard(partial(self.exclude_source, selection))))
        if selection.source is not None and selection.source.scan is not None:
            actions.append(("Open in Register", self._guard(partial(self.page.open_scan_review, selection.source.scan))))
        return actions

    def exclude_source(self, selection):
        """Exclude the pointed scan contribution or one photo point."""
        if selection.point is not None:
            return self.page.edits.set_photo_use(self.page.selected_face, selection.point, False)
        source = selection.source
        if source is not None and source.scan is not None:
            value = source.comparison
            reason = FaceExclusion("Excluded in Review", value.difference_mm, value.position_p)
            face = self.page.objects.face(self.page.selected_face)
            found = self.page.face_search.result(face.id)
            available = (*face.sources, *(found.sources if found is not None else ()))
            mark = next((candidate.mark_key for candidate in available
                         if candidate.kind == "mark" and candidate.label() == value.label), None)
            if mark is not None:
                return self._run(exclude_mark, (mark,), "Mark plane excluded.")
            return self._run(exclude_scan, (source.scan, reason), "Scan excluded from this face.")

    def open_scan(self):
        """Ask Register to open the overlap relevant to the scan in the chosen issue."""
        if self.issue is not None and self.issue.scan is not None:
            self.page.open_scan_review(self.issue.scan)

    def exclude_selected_scan(self):
        """Keep the reason and measured difference when rejecting a scan."""
        issue = self.issue
        if issue is not None and issue.kind is IssueKind.SCAN:
            reason = FaceExclusion(issue.kind.value, issue.difference_mm, issue.p)
            self._run(exclude_scan, (issue.scan, reason), "Scan excluded from this face.")

    def fit_region(self, bounds):
        """Replace the fit using the shared residual rectangle."""
        self._run(fit_in_region, (self.record, rectangle_contains(bounds)), "Fit replaced using the region.", scope=True)

    def accept(self):
        """Approve this face only for the currently measured inputs."""
        self._run(accept_face, (self.record,), "Face checked.", refit=False)

    def split(self):
        """Create a sibling from the part clicked in the scene."""
        if self.part is not None:
            self._run(separate_face, (self.record, self.part.contains), "Separate face made.", remember=False)

    def exclude_selected_part(self):
        """Record the part rejected using the residual patch."""
        if self.part is not None:
            reason = FaceExclusion(self.issue.kind.value, self.part.height_mm)
            self._run(exclude_part, (self.record, self.part.contains, reason), "Part excluded.")

    def can_undo_region(self, identity):
        """Whether this window has an earlier supported fit scope for the face."""
        history = self.history.get(identity, ())
        return bool(history and history[-1][0])

    def undo_region(self):
        """Restore the preceding fit scope for the current face."""
        if self.can_undo_region(self.page.selected_face):
            self.undo()

    def undo(self):
        """Restore the last inspection choice made for this face in this window."""
        identity = self.page.selected_face
        history = self.history.get(identity)
        if history:
            _, previous, refit = history[-1]
            self._run(change_inspection, (lambda _old: previous,), "Inspection choice undone.",
                      refit=refit, remember=False, undone=True)

    def _run(self, action, args, message, *, refit=True, remember=True, undone=False, scope=False):
        identity = self.page.selected_face
        if identity is None:
            raise UserError("Choose a face to inspect.")
        version = self.page.require_object_listing()
        root = self.window.project_state.view.root
        edit = partial(action, root, identity, *args, expected_version=version)
        self.page.run_edit(message, self._steps(root, identity, edit, message, refit, remember, undone, scope))

    def _steps(self, root, identity, edit, message, refit, remember, undone, scope):
        result = yield edit
        if remember:
            self.history[identity].append((scope, result.previous, refit))
        if undone:
            self.history[identity].pop()
        self.page.apply_objects(result.objects, refitting=refit)
        if result.created is not None:
            self.page.browser.choose_face(result.created)
        if refit:
            record = yield partial(refit_after_edit, root)
            self.page.faces.show_record(record)
        else:
            self.refresh(self.record)
        self.window.status(message, workspace="measure")
