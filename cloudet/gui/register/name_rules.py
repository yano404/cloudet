"""Keep one editable name-rules dialog current with the open project."""

from PySide6.QtCore import Qt

from cloudet.gui.common.errors import UserError


class NameRules:
    """Open the project rules editor and publish its changes."""

    def _name_rules_context(self):
        from cloudet.data.objects import load_objects
        from cloudet.data.photogrammetry import load_photogrammetry

        photo = load_photogrammetry(self.project_root)
        return [p.name for p in photo.points] if photo else [], load_objects(self.project_root)

    def refresh_name_rules(self):
        if self.name_rules_dialog is not None:
            names, objects = self._name_rules_context()
            self.name_rules_dialog.refresh_context(names, objects)

    def refresh_name_rules_from_inputs(self, photo, objects):
        """Keep an open rules editor current using the Objects browser's records."""
        if self.name_rules_dialog is not None:
            names = [point.name for point in photo.points] if photo is not None else []
            self.name_rules_dialog.refresh_context(names, objects)

    def edit_name_rules(self) -> None:
        self.require_editable()
        from cloudet.gui.register.name_rules_dialog import NameRulesDialog
        from cloudet.data.store import load_settings

        if self.project_root is None:
            raise UserError("Open a project to edit its rules.")
        if self.name_rules_dialog is not None:
            self.refresh_name_rules()
            self.name_rules_dialog.showNormal()
            self.name_rules_dialog.raise_()
            self.name_rules_dialog.activateWindow()
            return
        before = load_settings(self.project_root, warn=self.status)
        names, objects = self._name_rules_context()
        dlg = self.name_rules_dialog = NameRulesDialog(
            self, before, names, objects=objects,
            apply_rules=lambda old, new: self.guard(lambda: self._apply_name_rules(old, new)))
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.finished.connect(lambda _: setattr(self, "name_rules_dialog", None))
        dlg.show()

    def _apply_name_rules(self, before, after):
        from cloudet.gui.register.objects_ops import marker_rows
        from cloudet.register.object_edits import apply_marker_rows
        from cloudet.data.objects import Objects
        from cloudet.data.store import load_settings, save_settings_changes

        names, objects = self._name_rules_context()
        current = load_settings(self.project_root, warn=self.status)
        if before.name_rules != after.name_rules:
            if current.name_rules not in (before.name_rules, after.name_rules):
                raise UserError("Name rules were changed in another window. Close and reopen Name rules…")
            current = save_settings_changes(self.project_root, before, after, warn=self.status)
        rows = marker_rows(current.name_rules, names, objects or Objects())
        count = apply_marker_rows(self.project_root, rows)
        self.inputs_changed()
        self.objects_tab.update_create_button()
        self.status(f"{count} empty marker rows filled · existing assignments kept")
