"""Keep one editable name-rules dialog current with the open project."""

from functools import partial

from PySide6.QtCore import Qt

from cloudet.data import object_storage, photogrammetry
from cloudet.data.objects import Objects
from cloudet.data.settings import load_settings, save_settings_changes
from cloudet.gui.common.errors import UserError
from cloudet.gui.register.name_rules_dialog import NameRulesDialog
from cloudet.gui.register.objects_ops import name_rule_marker_rows
from cloudet.register.object_edits import apply_marker_rows
from cloudet.register.object_undo import reversible_object_edit


class NameRulesEditor:
    """Open the project rules editor and publish its changes."""

    def __init__(self, window):
        self.window = window
        self.dialog = None
        window.project_state.subscribe(self._project_changed)

    def _project_changed(self, fields):
        if "input_revision" not in fields:
            return
        panes = self.window.register_panes
        if panes.tabs.currentWidget() is not panes.objects_tab.page:
            self.refresh()

    def close(self):
        """Dismiss the current editor, if open."""
        if self.dialog is not None:
            self.dialog.reject()

    def _name_rules_context(self):
        photo = photogrammetry.load_photogrammetry(self.window.project_state.view.root)
        return [p.name for p in photo.points] if photo else [], object_storage.load_objects(self.window.project_state.view.root)

    def refresh(self):
        if self.dialog is not None:
            names, objects = self._name_rules_context()
            self.dialog.refresh_context(names, objects)

    def refresh_from_inputs(self, photo, objects):
        """Keep an open rules editor current using the Objects browser's records."""
        if self.dialog is not None:
            names = [point.name for point in photo.points] if photo is not None else []
            self.dialog.refresh_context(names, objects)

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
        before = load_settings(self.window.project_state.view.root, warn=partial(self.window.status, workspace="register"))
        names, objects = self._name_rules_context()
        dlg = self.dialog = NameRulesDialog(
            self.window, before, names, objects=objects,
            apply_rules=self._rules_applied)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.finished.connect(lambda _: setattr(self, "dialog", None))
        dlg.show()

    def _rules_applied(self, before, after):
        return self.window.guard(partial(self._apply_name_rules, before, after))

    def _apply_name_rules(self, before, after):
        names, objects = self._name_rules_context()
        current = load_settings(self.window.project_state.view.root, warn=partial(self.window.status, workspace="register"))
        if before.name_rules != after.name_rules:
            if current.name_rules not in (before.name_rules, after.name_rules):
                raise UserError("Name rules were changed in another window. Close and reopen Name rules…")
            current = save_settings_changes(self.window.project_state.view.root, before, after, warn=partial(self.window.status, workspace="register"))
        rows = name_rule_marker_rows(current.name_rules, names, objects or Objects())
        root = self.window.project_state.view.root
        count, undo = reversible_object_edit(root, partial(apply_marker_rows, root, rows),
                                             catalogue=lambda _count: object_storage.load_objects(root) or Objects())
        self.window.catalogue_edits.remember("Name rule assignments", root, undo)
        self.window.files.inputs_changed()
        self.window.register_panes.objects_tab.update_create_button()
        self.window.status(f"{count} empty marker rows filled · existing assignments kept", workspace="register")
