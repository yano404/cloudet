"""Keep one editable name-rules dialog current with the open project."""

from collections import Counter
from dataclasses import dataclass
from functools import partial

from PySide6.QtCore import Qt

from cloudet.data.files import project_writer
from cloudet.data.object_edits import apply_saved_name_rules
from cloudet.data.objects import Objects
from cloudet.data.operations.settings_edits import save_settings_changes
from cloudet.data.settings import CloudetSettings, load_settings
from cloudet.gui.common.errors import UserError
from cloudet.gui.register.name_rules_dialog import NameRulesDialog
from cloudet.gui.register.objects_ops import name_rule_marker_rows


@dataclass(frozen=True)
class _RuleApplication:
    settings: CloudetSettings
    objects: Objects | None = None
    summary: str = ""
    error: Exception | None = None


class NameRulesEditor:
    """Open the project rules editor and publish its changes."""

    def __init__(self, window):
        self.window = window
        self.dialog = None
        window.project_state.subscribe(self._project_changed)

    def _project_changed(self, fields):
        if "project" in fields:
            self.close()
        elif fields & {"catalogue_objects", "catalogue_photo"}:
            self.refresh()

    def close(self):
        """Dismiss the current editor, if open."""
        if self.dialog is not None:
            self.dialog.reject()

    def _photo_names(self):
        photo = self.window.project_state.view.catalogue.photo
        return [point.name for point in photo.points] if photo else []

    def refresh(self):
        """Update the open editor's preview when the catalogue inputs change."""
        if self.dialog is not None:
            self.dialog.refresh_context(self._photo_names())

    def edit(self) -> None:
        """Open the modeless editor or bring the existing one to the front."""
        self.window.files.require_editable()
        if self.window.project_state.view.root is None:
            raise UserError("Open a project to edit its rules.")
        if self.dialog is not None:
            self.refresh()
            self.dialog.showNormal()
            self.dialog.raise_()
            self.dialog.activateWindow()
            return
        before = self.window.project_state.view.settings
        dlg = self.dialog = NameRulesDialog(
            self.window, before, self.window.objects_model, self._photo_names(),
            apply_rules=lambda original, requested: self._rules_applied(dlg, original, requested))
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.finished.connect(lambda _: self._dialog_finished(dlg))
        dlg.show()

    def _dialog_finished(self, dialog):
        if self.dialog is dialog:
            self.dialog = None

    def _rules_applied(self, dialog, before, after):
        if self.dialog is not dialog:
            return False
        return self.window.guard(partial(self._start_application, (before, after), dialog=dialog))

    def create_from_names(self):
        """Apply the saved project rule to the remaining unassigned markers."""
        self._start_application()

    def _start_application(self, settings_edit=None, *, dialog=None):
        window = self.window
        window.files.require_editable()
        state = window.project_state
        view, opening = state.view, state.project_generation
        if view.root is None:
            raise UserError("Open a project to apply its name rules.")
        names = tuple(self._photo_names())
        snapshot = window.objects_model.saved_objects
        warnings = []
        work = partial(_apply_name_rules, view.root, names, snapshot, view.catalogue.photo_digest, settings_edit, warnings)

        def current_project():
            return not window.closed and state.project_generation == opening and state.view.root == view.root

        def steps():
            result = None
            succeeded = False
            try:
                try:
                    result = yield work
                except (OSError, ValueError) as error:
                    if current_project():
                        window.status(" · ".join([*dict.fromkeys(warnings), str(error)]), workspace="register")
                    return
                if not current_project():
                    return
                state.update(settings=result.settings)
                if result.objects is not None:
                    state.publish_objects(result.objects)
                window.register_panes.objects_tab.refresh_commands()
                if result.error is not None:
                    message = f"Name rule assignments could not be saved. {result.error}"
                    window.job_queue.sequence.report_failure("Name rules", message)
                else:
                    message = result.summary
                    succeeded = True
                window.status(" · ".join([*dict.fromkeys(warnings), message]), workspace="register")
            finally:
                if dialog is not None and dialog is self.dialog and current_project():
                    dialog.finish_application(None if result is None else result.settings, succeeded=succeeded)

        title = "Applying name rules …"
        window.status_now(title, workspace="register")
        window.edit_history.start_edit_work(title, steps(), workspace="register", label="Apply name rules")


def _apply_name_rules(root, names, snapshot, photo_digest, settings_edit, warnings):
    with project_writer(root):
        current = load_settings(root, warn=warnings.append)
        if settings_edit is None:
            if not current.name_rules.configured:
                raise UserError("Set up Name rules… before creating objects from names.")
        else:
            before, after = settings_edit
            if current.name_rules not in (before.name_rules, after.name_rules):
                raise UserError("Name rules were changed in another window. Close and reopen Name rules…")
            if before.name_rules != after.name_rules:
                current = save_settings_changes(root, before, after, workspace="project", warn=warnings.append)
        rows = name_rule_marker_rows(current.name_rules, names, snapshot)
        try:
            updated, count = apply_saved_name_rules(root, rows, snapshot, set(names), current.name_rules, photo_digest)
        except (OSError, ValueError) as error:
            return _RuleApplication(current, error=error)
        return _RuleApplication(current, updated if count else None, _assignment_summary(snapshot, updated, rows, count))


def _assignment_summary(snapshot, updated, rows, count):
    objects_added = len(updated.objects) - len(snapshot.objects)
    faces_added = sum(1 for _ in updated.faces()) - sum(1 for _ in snapshot.faces())
    skipped = Counter(row.problem for row in rows if row.problem and not row.target_face)
    details = [f"{number} skipped ({reason})" for reason, number in sorted(skipped.items())]
    conflicts = sum(row.conflicts_assignment for row in rows)
    if conflicts:
        details.append(f"{conflicts} kept on their assigned face (rule gives a different face)")
    summary = f"Created {objects_added} objects · {faces_added} faces · {count} marker assignments"
    return " · ".join([summary, *details])
