"""Save decisions about one inspected face and update its supporting fit."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from cloudet.data.face_decisions import FaceExclusion
from cloudet.data.files import project_writer
from cloudet.data.object_storage import objects_version
from cloudet.gui.common.catalogue_edits import RestoredCatalogue
from cloudet.gui.common.errors import UserError
from cloudet.measure.face_point_rows import rectangle_contains
from cloudet.measure.inspection import IssueKind
from cloudet.measure.inspection_edits import (
    InspectionChange, accept_face, apply_inspection_edit, exclude_mark, exclude_part, exclude_scan, fit_in_region,
    separate_face,
)
from cloudet.measure.survey_workflow import refit_after_edit


@dataclass(frozen=True)
class _InspectionSave:
    root: Path
    face: str
    label: str
    status: str
    save: Callable
    approval: Callable | None


class InspectionEdits:
    """Run a guarded edit against the inspected face and its adopted result."""

    def __init__(self, view):
        self.view = view
        self.page = view.page
        self.window = view.window

    def source_actions(self, target, selection):
        """Build the legend's context menu for its actual source."""
        actions = []
        if target is not None and not self.window.files.read_only:
            actions.append(("Exclude from this face", self.view.guard(partial(self.exclude_source, target, selection))))
        if selection.source is not None and selection.source.scan is not None:
            actions.append(("Open in Register", self.view.guard(partial(self.page.open_scan_review, selection.source.scan))))
        return actions

    def exclude_source(self, target, selection):
        """Exclude the pointed scan contribution or one photo point."""
        target = self.view.require_target(target)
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
        issue = self.view.target.issue
        if issue is not None and issue.scan is not None:
            self.page.open_scan_review(issue.scan)

    def exclude_selected_scan(self):
        """Keep the reason and measured difference when rejecting a scan."""
        issue = self.view.target.issue
        if issue is not None and issue.kind is IssueKind.SCAN:
            reason = FaceExclusion(issue.kind.value, issue.difference_mm, issue.p)
            self._run(exclude_scan, (issue.scan, reason), "Scan excluded from this face.")

    def fit_region(self, target, bounds):
        """Replace the fit using the shared residual rectangle."""
        target = self.view.require_target(target)
        self._run(fit_in_region, (target.record, rectangle_contains(bounds)), "Fit replaced using the region.",
                  target=target)

    def accept(self):
        """Approve this face only for the currently measured inputs."""
        target = self.view.require_target(self.view.target)
        if target.issue is None:
            raise UserError("Choose a finding to check.")
        rules = self.window.project_state.view.settings.rules

        def prepare(root, objects_version):
            remaining = tuple(issue for issue in self.view.issues if issue.key != target.issue.key)
            self.view.show_pending(remaining)
            return partial(_save_approval, root, target, objects_version)

        self._run_edit(target, "Face approval", "Updating the list…", prepare,
                       approval=partial(self.view.show_approval, target, rules))

    def split(self):
        """Create a sibling from the part clicked in the scene."""
        target = self.view.target
        if target.part_selected:
            self._run(separate_face, (target.record, target.issue.patch.contains), "Separate face made.",
                      target=target)

    def exclude_selected_part(self):
        """Record the part rejected using the residual patch."""
        target = self.view.target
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
        target = self.view.require_target(self.view.target if target is None else target)
        entry = self.window.edit_history.latest(("inspection", target.face))
        if entry is not None:
            self.window.edit_history.undo(entry)

    def _run(self, action, args, message, *, target=None):
        target = self.view.require_target(self.view.target if target is None else target)

        def prepare(root, objects_version):
            save = partial(action, root, target.face, *args, expected_version=objects_version)
            return partial(_save_inspection, root, target.record, save)

        self._run_edit(target, "Inspection choice", message, prepare)

    def _run_edit(self, target, label, status, prepare, *, approval=None):
        objects_version = self.page.catalogue.require_version()
        root = self.window.project_state.view.root
        edit = _InspectionSave(root, target.face, label, status, prepare(root, objects_version), approval)
        self.page.run_edit(status, self._edit_steps(edit))

    def _register_choice(self, root, identity, result, label):
        if result.undo is not None:
            face = result.face_to_select or identity
            restore = partial(_restore_choice, result.undo)
            self.window.catalogue_edits.remember_choice(label, root, restore, face=face, kind=result.kind)

    def _edit_steps(self, edit: _InspectionSave):
        try:
            result, saved_version = yield edit.save
        except (OSError, KeyError, ValueError) as error:
            if edit.approval is None:
                raise
            self.view.show_result(self.view.result)
            self.window.status(f"Face could not be checked: {error}", workspace="measure")
            return
        self._register_choice(edit.root, edit.face, result, edit.label)
        if edit.approval is not None:
            edit.approval(saved_version)
        self.page.apply_objects(result.objects, refitting=result.requires_fit)
        if result.face_to_select is not None:
            self.page.browser.choose_face(result.face_to_select)
        if result.requires_fit:
            record = yield partial(refit_after_edit, edit.root)
            self.page.faces.show_record(record)
        elif edit.approval is None:
            self.refresh(self.view.record)
        self.window.status("Face checked." if edit.approval is not None else edit.status, workspace="measure")


def _save_inspection(root, record, save):
    return apply_inspection_edit(root, record, save), None


def _save_approval(root, target, expected_objects_version):
    with project_writer(root):
        result = accept_face(root, target.face, target.record, expected_version=expected_objects_version)
        return result, objects_version(root)


def _restore_choice(undo, root):
    result = undo(root)
    return RestoredCatalogue(result.objects, result.requires_fit, result.face_to_select)
