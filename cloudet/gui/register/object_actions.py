"""Apply object, face and photogrammetry assignment commands."""

from functools import partial

from cloudet.register import object_edits
from cloudet.register.matching import rematch_project
from cloudet.register.object_undo import reversible_object_edit
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.object_dialogs import ask_text


class ObjectActions:
    """Collect the requested edit and hand it to the project's write functions."""

    def edit(self, op: str, target, value=None) -> None:
        self.window.files.require_editable()

        root = self.window.project_state.view.root
        try:
            command = partial(object_edits.edit_objects, root, op, target, value)
            objects, undo = reversible_object_edit(root, command)
        except (KeyError, ValueError) as e:
            raise UserError(f"{op}: {e}") from e
        self.window.status(f"{op}: {target}" + (f" → {value}" if value is not None else "") + " (objects.json)", workspace="register")
        self.window.catalogue_edits.remember(op.capitalize(), root, undo)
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
        view = self.window.project_state.view
        try:
            edit = rematch_project(view.root, view.settings.registration, near_mm=view.settings.rules.photo_near_mm)
        except (OSError, ValueError) as e:
            raise UserError(f"not matched: {e}") from e
        self.window.edit_history.remember("Match to stickers", view.root, partial(self._undo_matching, view.root, edit))
        result = edit.after
        self.refresh_matching(f"{len(result.used_pairs())} points matched, RMS {result.rms_mm * 1e3:.0f} µm · "
                               f"{len(result.unmatched_photo)} without a counterpart · Undo")

    def _undo_matching(self, root, edit):
        edit.undo(root)
        self.refresh_matching("Sticker matching undone.")

    def refresh_matching(self, message):
        """Reload observations and refresh the scene after a matching edit."""
        self.window.files.inputs_changed(precheck=False)
        self.window.register_panes.precheck.after_reload(announce=False)
        if self.window.workspace == "register":
            self.refresh(completed=message)
        else:
            self.window.status(message, workspace=self.window.workspace)
