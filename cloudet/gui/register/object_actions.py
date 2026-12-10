"""Apply object, face and photogrammetry assignment commands."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QInputDialog

from cloudet.gui.common.errors import UserError

from .match_dialog import ChangeMatchDialog


class ObjectActions:
    """Collect the requested edit and hand it to the project's write functions."""

    def edit(self, op: str, target, value=None) -> None:
        self.win.files.require_editable()
        from cloudet.register.object_edits import edit_objects

        try:
            objects = edit_objects(self.win.project_state.view.root, op, target, value)
        except (KeyError, ValueError) as e:
            raise UserError(f"{op}: {e}") from e
        self.win.status(f"{op}: {target}" + (f" → {value}" if value is not None else "") + " (objects.json)")
        self.publish_object_edit(objects)

    def update_create_button(self) -> None:
        if hasattr(self, "action_bar"):
            for index in range(self.action_bar.count()):
                self.action_bar.itemAt(index).widget().setEnabled(not self.win.files.read_only)
        settings = self.win.project_state.view.settings
        enabled = settings is not None and settings.name_rules.configured
        self.create_btn.setEnabled(enabled and not self.win.files.read_only)
        self.create_btn.setToolTip("Preview additions from the project's naming rules." if enabled else
                                   "No name rules yet: Name rules… first.")

    def create(self) -> None:
        self.win.files.require_editable()
        self.win.name_rules.edit()

    def _ask_text(self, title: str, label: str, value: str = "") -> str | None:
        dlg = QInputDialog(self.win)
        dlg.setWindowTitle(title)
        dlg.setLabelText(label)
        dlg.setTextValue(value)
        if self.win.run_dialog(dlg) != QDialog.Accepted:
            return None
        return dlg.textValue()

    def _ask_item(self, title: str, label: str, items: list[str]) -> str | None:
        dlg = QInputDialog(self.win)
        dlg.setWindowTitle(title)
        dlg.setLabelText(label)
        dlg.setComboBoxItems(items)
        dlg.setComboBoxEditable(False)
        if self.win.run_dialog(dlg) != QDialog.Accepted:
            return None
        return dlg.textValue()

    def ask_rename(self, what: str, target: str, old: str) -> None:
        name = self._ask_text(f"Rename the {what}", f"New name of {old}:", old)
        if name is not None and name.strip() != old:
            self.edit(f"rename {what}", target, name)

    def move_selected_photo(self, fallback=None) -> None:
        self.win.files.require_editable()
        names = [data[1] for item in self.tree.selectedItems()
                 if (data := item.data(0, Qt.UserRole)) and data[0] == "photo"]
        names.extend(key[1] for key in self.win.register_panes.table.selected_keys() if key[0] == "photo")
        names.extend(self.photo_pick)
        if not names and fallback is not None:
            names = [fallback]
        self.ask_move_photo(names)

    def ask_move_photo(self, names) -> None:
        from cloudet.gui.register.point_assignment import MovePhotoDialog
        from cloudet.data.objects import Objects, load_objects
        from cloudet.data.photogrammetry import load_photogrammetry

        root = self.win.project_state.view.root
        photo = load_photogrammetry(root)
        if not photo or not photo.points:
            raise UserError("Read the photogrammetry points first.")
        selected = {names} if isinstance(names, str) else set(names)

        def add_face():
            chosen = self.new_face()
            return load_objects(root) or Objects(), chosen

        dlg = MovePhotoDialog(self.win, photo.points, load_objects(root) or Objects(),
                              selected & {p.name for p in photo.points}, add_face)
        if self.win.run_dialog(dlg) == QDialog.Accepted and dlg.move.isEnabled():
            self.photo_pick.difference_update(dlg.selected())
            self.edit("move photo", dlg.selected(), dlg.faces.currentData())

    def ask_move_face(self, fid: str) -> None:
        choices = {o.name: o.id for o in self.objs.objects}
        choices["Unassigned"] = None
        got = self._ask_item("Move a face", f"Object for {fid}:", list(choices))
        if got:
            self.edit("move face", fid, choices[got])

    def new_object(self) -> None:
        self.win.files.require_editable()
        name = self._ask_text("New object", "Name (e.g. chamber, floor, rail):")
        if name and name.strip():
            self.edit("new object", name.strip().replace(" ", "_"), name.strip())

    def new_face(self) -> str | None:
        self.win.files.require_editable()
        from cloudet.data.objects import Objects, load_objects

        objs = load_objects(self.win.project_state.view.root) or Objects()
        choices = {f"{obj.name} ({obj.id})": obj.id for obj in objs.objects}
        choices["Unassigned"] = None
        owner = self._ask_item("New face", "Object:", list(choices)) if objs.objects else "Unassigned"
        if owner is None:
            return
        name = self._ask_text("New face", "Face name:")
        if name and name.strip():
            self.edit("new face", choices[owner], name.strip())
            if self.objs is not None:
                oid = choices[owner]
                faces = self.objs.object(oid).faces if oid is not None else self.objs.unassigned
                return next((f.id for f in faces if f.name == name.strip()), None)
        return None

    def mark_faces(self) -> None:
        self.win.files.require_editable()
        from cloudet.gui.register.mark_face_assignment import MarkFacesDialog
        from cloudet.register.object_edits import save_mark_assignments
        from cloudet.register.assign import assign_mark_faces
        from cloudet.data.objects import Objects, load_objects
        from cloudet.register.object_inputs_view import mark_faces

        root = Path(self.win.project_state.view.root)
        self.win.status_now("Reading the Mark planes …")
        objs = load_objects(root) or Objects()
        marks = mark_faces(root, values=self.win.project_state.view.settings.rules)
        before = assign_mark_faces(objs, marks).given
        self.win.status(f"Read {len(marks)} Mark planes")
        dlg = MarkFacesDialog(self.win, marks, objs.faces(), before)
        if self.win.run_dialog(dlg) != QDialog.Accepted:
            return
        if mark_faces(root, values=self.win.project_state.view.settings.rules) != marks:
            raise UserError("Mark faces changed while the table was open. Open Mark faces… again.")
        save_mark_assignments(root, marks, before, dlg.assignments())
        self.refresh()

    def match(self) -> None:
        self.win.files.require_editable()
        from cloudet.register.photo_matching import match_project

        self.win.status_now("Matching photogrammetry points to stickers …")
        self.win.files.refresh_from_disk(precheck=False)
        try:
            res = match_project(self.win.project_state.view.root, self.win.project_state.view.settings.registration,
                                near_mm=self.win.project_state.view.settings.rules.photo_near_mm)
        except (OSError, ValueError) as e:
            raise UserError(f"not matched: {e}") from e
        self.refresh()
        self.win.status(f"photogrammetry: {len(res.used_pairs())} matched, RMS {res.rms_mm * 1e3:.0f} µm, "
                        f"{len(res.unmatched_photo)} without a counterpart; pairs by hand kept")

    def ask_change(self, photo: str) -> None:
        from cloudet.register.matching import candidates

        dlg = ChangeMatchDialog(self.win, photo, self._pair(photo), candidates(self.win.project_state.view.root, photo))
        if self.win.run_dialog(dlg) != QDialog.Accepted:
            return
        op, marker, reason = dlg.answer()
        self.change(op, photo, marker, reason)

    def change(self, op: str, photo: str, marker: str | None, reason: str) -> None:
        from cloudet.register.matching import change_project_match

        try:
            change_project_match(self.win.project_state.view.root, op, photo, reason=reason, marker=marker)
        except (OSError, ValueError) as e:
            raise UserError(f"{photo}: not changed: {e}") from e
        self.win.status(f"{photo}: {op}" + (f" {marker}" if marker else "") + " — applies at the next Adjust")
        self.refresh()
