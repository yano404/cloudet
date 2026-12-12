"""Apply object, face and photogrammetry assignment commands."""

from functools import partial

from cloudet.data.files import project_writer
from cloudet.data.settings import load_settings
from cloudet.register import object_edits
from cloudet.register.matching import rematch_project
from cloudet.register.object_undo import reversible_object_edit
from cloudet.gui.common.edit_history import UndoRecord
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

        title = "Matching photogrammetry points to stickers …"
        self.window.status_now(title, workspace="register")
        root = self.window.project_state.view.root
        self.window.run_steps(title, self._match_steps(root), workspace="register")

    def _match_steps(self, root):
        try:
            result, restore = yield partial(_match_current_inputs, root)
        except (OSError, ValueError) as error:
            self.window.status(f"Points could not be matched: {error}", workspace="register")
            return
        self.window.edit_history.record(UndoRecord(
            "Match to stickers", root, restore,
            lambda _result, _workspace: self.after_stickers_saved("Sticker matching undone."),
        ))
        self.after_stickers_saved(f"{len(result.used_pairs())} points matched, RMS {result.rms_mm * 1e3:.0f} µm · "
                               f"{len(result.unmatched_photo)} without a counterpart · Undo")


def _match_current_inputs(root):
    with project_writer(root):
        settings = load_settings(root)
        return rematch_project(root, settings.registration, near_mm=settings.rules.photo_near_mm)
