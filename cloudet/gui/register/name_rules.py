"""Keep one editable name-rules dialog current with the open project."""

from collections import Counter
from functools import partial

from PySide6.QtCore import Qt

from cloudet.data.settings import load_settings, save_settings_changes
from cloudet.gui.common.errors import UserError
from cloudet.gui.register.name_rules_dialog import NameRulesDialog
from cloudet.gui.register.objects_ops import name_rule_marker_rows
from cloudet.data.object_edits import apply_saved_name_rules
from cloudet.data.object_undo import reversible_object_edit


class NameRulesEditor:
    """Open the project rules editor and publish its changes."""

    def __init__(self, window):
        self.window = window
        self.dialog = None
        window.project_state.subscribe(self._project_changed)

    def _project_changed(self, fields):
        if fields & {"catalogue_objects", "catalogue_photo"}:
            self.refresh()

    def close(self):
        """Dismiss the current editor, if open."""
        if self.dialog is not None:
            self.dialog.reject()

    def _photo_names(self):
        photo = self.window.project_state.view.catalogue.photo
        return [point.name for point in photo.points] if photo else []

    def refresh(self):
        if self.dialog is not None:
            self.dialog.refresh_context(self._photo_names())

    def edit(self) -> None:
        self.window.files.require_editable()
        # Load the editor and its model only when the user opens it.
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
            apply_rules=self._rules_applied)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.finished.connect(lambda _: setattr(self, "dialog", None))
        dlg.show()

    def _rules_applied(self, before, after):
        return self.window.guard(partial(self._apply_name_rules, before, after))

    def _apply_name_rules(self, before, after):
        current = load_settings(self.window.project_state.view.root, warn=partial(self.window.status, workspace="register"))
        if before.name_rules != after.name_rules:
            if current.name_rules not in (before.name_rules, after.name_rules):
                raise UserError("Name rules were changed in another window. Close and reopen Name rules…")
            current = save_settings_changes(self.window.project_state.view.root, before, after, authored=True,
                                            warn=partial(self.window.status, workspace="register"))
        self._create_catalogue_entries(current)

    def create_from_names(self):
        """Apply the saved project rule to the remaining unassigned markers."""
        root = self.window.project_state.view.root
        settings = load_settings(root, warn=partial(self.window.status, workspace="register"))
        if not settings.name_rules.configured:
            raise UserError("Set up Name rules… before creating objects from names.")
        self._create_catalogue_entries(settings)

    def _create_catalogue_entries(self, current):
        names = self._photo_names()
        state = self.window.project_state
        state.update(settings=current)
        view = state.view
        root, snapshot = view.root, self.window.objects_model.saved_objects
        rows = name_rule_marker_rows(current.name_rules, names, snapshot)
        apply = partial(apply_saved_name_rules, root, rows, snapshot, set(names), current.name_rules,
                        view.catalogue.photo_digest)
        (updated, count), undo = reversible_object_edit(root, apply, catalogue=lambda result: result[0],
                                                         before_objects=snapshot, authored=True)
        if count:
            self.window.catalogue_edits.remember("Name rule assignments", root, undo)
            state.publish_objects(updated)
        self.window.register_panes.objects_tab.refresh_commands()
        objects_added = len(updated.objects) - len(snapshot.objects)
        faces_added = sum(1 for _ in updated.faces()) - sum(1 for _ in snapshot.faces())
        skipped = Counter(row.problem for row in rows if row.problem and not row.target_face)
        details = [f"{number} skipped ({reason})" for reason, number in sorted(skipped.items())]
        conflicts = sum(row.conflicts_assignment for row in rows)
        if conflicts:
            details.append(f"{conflicts} kept on their assigned face (rule gives a different face)")
        summary = f"Created {objects_added} objects · {faces_added} faces · {count} marker assignments"
        self.window.status(" · ".join([summary, *details]), workspace="register")
