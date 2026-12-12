"""Apply object, face and photogrammetry assignment commands."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog

from cloudet.data import object_storage, photogrammetry
from cloudet.data.objects import Objects
from cloudet.register import mark_assignments, matching, object_edits, photo_matching
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.object_dialogs import ask_destination, ask_mark_faces, ask_new_face, ask_text, object_options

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

    def move_selected_photo(self, fallback=None) -> None:
        self.window.files.require_editable()
        names = [data[1] for item in self.tree.selectedItems()
                 if (data := item.data(0, Qt.UserRole)) and data[0] == "photo"]
        names.extend(key[1] for key in self.window.register_panes.table.selected_keys() if key[0] == "photo")
        names.extend(self.photo_pick)
        if not names and fallback is not None:
            names = [fallback]
        self.ask_move_photo(names)

    def ask_move_photo(self, names) -> None:
        # Load the assignment editor only for the action that displays it.
        from cloudet.gui.register.point_assignment import MovePhotoDialog

        root = self.window.project_state.view.root
        photo = photogrammetry.load_photogrammetry(root)
        if not photo or not photo.points:
            raise UserError("Read the photogrammetry points first.")
        selected = {names} if isinstance(names, str) else set(names)

        def add_face():
            chosen = self.new_face()
            return object_storage.load_objects(root) or Objects(), chosen

        dlg = MovePhotoDialog(self.window, photo.points, object_storage.load_objects(root) or Objects(),
                              selected & {p.name for p in photo.points}, add_face)
        if self.window.dialogs.run(dlg) == QDialog.Accepted and dlg.move.isEnabled():
            self.photo_pick.difference_update(dlg.selected())
            self.edit("move photo", dlg.selected(), dlg.faces.currentData())

    def ask_move_face(self, fid: str) -> None:
        destination = ask_destination(self.window, "Move a face", f"Object for {fid}:",
                                      object_options(self.objs.objects))
        if destination is not None:
            self.edit("move face", fid, destination.identity)

    def new_object(self) -> None:
        self.window.files.require_editable()
        name = ask_text(self.window, "New object", "Name (e.g. chamber, floor, rail):")
        if name and name.strip():
            self.edit("new object", name.strip().replace(" ", "_"), name.strip())

    def new_face(self) -> str | None:
        self.window.files.require_editable()

        objs = object_storage.load_objects(self.window.project_state.view.root) or Objects()
        choice = ask_new_face(self.window, objs)
        if choice is not None:
            owner, name = choice
            self.edit("new face", owner, name)
            if self.objs is not None:
                faces = self.objs.object(owner).faces if owner is not None else self.objs.unassigned
                return next((f.id for f in faces if f.name == name), None)
        return None

    def mark_faces(self) -> None:
        self.window.files.require_editable()

        view = self.window.project_state.view
        self.window.status_now("Reading the Mark planes …", workspace="register")
        selection = mark_assignments.read_mark_choices(view.root, view.settings.rules)
        self.window.status(f"Read {len(selection.marks)} Mark planes", workspace="register")
        choices = ask_mark_faces(self.window, selection)
        if choices is None:
            return
        try:
            mark_assignments.apply_mark_choices(view.root, view.settings.rules, selection, choices)
        except ValueError as error:
            raise UserError(str(error)) from error
        self.refresh()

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
