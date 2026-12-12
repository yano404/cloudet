"""Apply object, face and photogrammetry assignment commands."""

from PySide6.QtWidgets import QDialog

from cloudet.register import matching, object_edits, photo_matching
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.object_dialogs import ask_text

from .match_dialog import ChangeMatchDialog


class ObjectActions:
    """Collect the requested edit and hand it to the project's write functions."""

    def edit(self, op: str, target, value=None) -> None:
        self.window.files.require_editable()

        try:
            objects = object_edits.edit_objects(self.window.project_state.view.root, op, target, value)
        except (KeyError, ValueError) as e:
            raise UserError(f"{op}: {e}") from e
        self.window.status(f"{op}: {target}" + (f" → {value}" if value is not None else "") + " (objects.json)", workspace="register")
        self.publish_object_edit(objects)

    def update_create_button(self) -> None:
        for button in self.edit_buttons:
            button.setEnabled(not self.window.files.read_only)
        settings = self.window.project_state.view.settings
        enabled = settings is not None and settings.name_rules.configured
        self.create_btn.setEnabled(enabled and not self.window.files.read_only)
        self.create_btn.setToolTip("Preview additions from the project's naming rules." if enabled else
                                   "No name rules yet: Name rules… first.")

    def create(self) -> None:
        self.window.files.require_editable()
        self.window.name_rules.edit()

    def ask_rename(self, what: str, target: str, old: str) -> None:
        name = ask_text(self.window, f"Rename the {what}", f"New name of {old}:", old)
        if name is not None and name.strip() != old:
            self.edit(f"rename {what}", target, name)

    def new_object(self) -> None:
        self.window.files.require_editable()
        name = ask_text(self.window, "New object", "Name (e.g. chamber, floor, rail):")
        if name and name.strip():
            self.edit("new object", name.strip().replace(" ", "_"), name.strip())

    def match(self) -> None:
        self.window.files.require_editable()

        self.window.status_now("Matching photogrammetry points to stickers …", workspace="register")
        self.window.files.refresh_from_disk(precheck=False)
        try:
            res = photo_matching.match_project(self.window.project_state.view.root, self.window.project_state.view.settings.registration,
                                near_mm=self.window.project_state.view.settings.rules.photo_near_mm)
        except (OSError, ValueError) as e:
            raise UserError(f"not matched: {e}") from e
        self.refresh()
        self.window.status(f"photogrammetry: {len(res.used_pairs())} matched, RMS {res.rms_mm * 1e3:.0f} µm, "
                        f"{len(res.unmatched_photo)} without a counterpart; pairs by hand kept", workspace="register")

    def ask_change(self, photo: str) -> None:

        dlg = ChangeMatchDialog(self.window, photo, self._pair(photo), matching.candidates(self.window.project_state.view.root, photo))
        if self.window.dialogs.run(dlg) != QDialog.Accepted:
            return
        op, marker, reason = dlg.answer()
        self.change(op, photo, marker, reason)

    def change(self, op: str, photo: str, marker: str | None, reason: str) -> None:

        try:
            matching.change_project_match(self.window.project_state.view.root, op, photo, reason=reason, marker=marker)
        except (OSError, ValueError) as e:
            raise UserError(f"{photo}: not changed: {e}") from e
        self.window.status(f"{photo}: {op}" + (f" {marker}" if marker else "") + " — applies at the next Adjust", workspace="register")
        self.refresh()
