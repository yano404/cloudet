"""Apply object, face and photogrammetry assignment commands."""

from functools import partial

from cloudet.data.files import project_writer
from cloudet.data.settings import load_settings
from cloudet.surfaces import catalogue_edits
from cloudet.register.matching import rematch_project
from cloudet.data.objects import Objects
from cloudet.data.object_undo import reversible_object_edit
from cloudet.gui.common.edit_history import UndoRecord
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.object_dialogs import ask_text


class ObjectActions:
    """Run the Objects Browser's explicit catalogue and matching commands."""

    def __init__(self, tab):
        self.tab = tab
        self.window = tab.window

    def edit(self, op: str, target, value=None) -> None:
        self.window.files.require_editable()

        view = self.window.project_state.view
        root, snapshot = view.root, view.catalogue.objects or Objects()
        try:
            command = partial(catalogue_edits.edit_objects, root, op, target, value, snapshot=snapshot, authored=True)
            objects, undo = reversible_object_edit(root, command, before_objects=snapshot, authored=True)
        except (KeyError, ValueError) as e:
            raise UserError(f"{op}: {e}") from e
        message = f"{op}: {value}" if target is None and op == "new object" else f"{op}: {target}"
        if value is not None and (target is not None or op != "new object"):
            message += f" → {value}"
        message += " (objects.json)"
        self.window.catalogue_edits.remember(op.capitalize(), root, undo)
        self.tab.publish_object_edit(objects, completed=message)

    def create(self) -> None:
        self.window.files.require_editable()
        self.window.name_rules.create_from_names()

    def ask_rename(self, what: str, target: str, old: str) -> None:
        name = ask_text(self.window, f"Rename the {what}", f"New name of {old}:", old)
        if name is not None and name.strip() != old:
            self.edit(f"rename {what}", target, name)

    def new_object(self) -> None:
        self.window.files.require_editable()
        name = ask_text(self.window, "New object", "Name (e.g. chamber, floor, rail):")
        if name and name.strip():
            self.edit("new object", None, name.strip())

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
            lambda saved, _workspace: self.tab.after_stickers_saved("Sticker matching undone.",
                                                                    adopted={"matches": saved}),
            operation_id=getattr(restore, "operation_id", None),
        ))
        self.tab.after_stickers_saved(f"{len(result.used_pairs())} points matched, RMS {result.rms_mm * 1e3:.0f} µm · "
                               f"{len(result.unmatched_photo)} without a counterpart · Undo", adopted={"matches": result})


def _match_current_inputs(root):
    with project_writer(root):
        settings = load_settings(root)
        return rematch_project(root, settings.registration, near_mm=settings.rules.photo_near_mm)
