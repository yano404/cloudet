"""Apply explicit changes to device names and membership."""

from functools import partial

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QInputDialog

from cloudet.gui.common.checked_choices import CheckedChoices
from cloudet.gui.common.errors import UserError
from cloudet.gui.project_selection import PositionKey
from cloudet.register.position_edits import edit_position, move_cone_file, move_scans


class PositionEdits:
    """Read the current selection and submit the chosen project edit."""

    def __init__(self, window, positions):
        self.window = window
        self.positions = positions

    def rename(self, pid, name):
        """Validate and save the name of an existing position."""
        self.window.files.require_editable()
        old = self.window.project_state.view.scans.position_name(pid)
        if not name.strip():
            self.positions.card.name_editor.setText(old)
            self.positions.refresh()
        elif name.strip() != old:
            self.window.files.edit_inputs(partial(edit_position, self.window.project_state.view.root, pid, name.strip()))
        else:
            self.positions.card.name_editor.setText(old)

    def new_position(self):
        """Ask for a name and create a position with no measurements."""
        self.window.files.require_editable()
        dlg = QInputDialog(self.window)
        dlg.setWindowTitle("New position")
        dlg.setLabelText("Name:")
        if self.window.dialogs.run(dlg) == QDialog.Accepted and dlg.textValue().strip():
            key = self.window.files.edit_inputs(
                partial(edit_position, self.window.project_state.view.root, None, dlg.textValue().strip())
            )
            self.positions.index.reveal_position_key(PositionKey(key))

    def _destination(self):
        dlg = QInputDialog(self.window)
        dlg.setWindowTitle("Move to position")
        dlg.setLabelText("Device position:")
        choices = {f"{p.name} ({p.id[:12]})": p.id for p in self.window.project_state.view.scans.positions}
        choices["Not in a position"] = ""
        dlg.setComboBoxItems(list(choices))
        if self.window.dialogs.run(dlg) == QDialog.Accepted:
            return choices[dlg.textValue()]
        return None

    def move_selected(self):
        """Move the selected scan or cone file to the chosen position."""
        self.window.files.require_editable()
        key = self.positions.tree.currentIndex().siblingAtColumn(0).data(Qt.UserRole)
        if not key or key[0] not in ("scan", "cone file"):
            raise UserError("Select a scan or a cone file to move.")
        target = self._destination()
        if target is None:
            return
        root = self.window.project_state.view.root
        edit = partial(move_scans, root, target, [key[1]]) if key[0] == "scan" else (
            partial(move_cone_file, root, key[1], key[2], target)
        )
        self.window.files.edit_inputs(edit)

    def change_scans(self, pid):
        """Choose the complete set of scans belonging to this position."""
        self.window.files.require_editable()
        scans = self.window.project_state.view.scans
        choices = [(scan.id, scan.id) for scan in scans]
        selected = [scan.id for scan in scans if scan.position_key == pid]
        dlg = CheckedChoices(self.window, "Scans measured at this position", choices, selected)
        if self.window.dialogs.run(dlg) == QDialog.Accepted:
            self.window.files.edit_inputs(partial(
                move_scans, self.window.project_state.view.root, pid, dlg.selected_keys(), replace_members=True
            ))

    def change_cones(self, pid):
        """Choose a cone file from the position and move it."""
        self.window.files.require_editable()
        dlg = QInputDialog(self.window)
        dlg.setWindowTitle("Cone file at this position")
        dlg.setLabelText("Select a file to move:")
        files = {name: key for key, name in self.positions.membership.files if key == pid}
        if not files:
            raise UserError("Select a cone file in the tree or import a new file.")
        dlg.setComboBoxItems(list(files))
        if self.window.dialogs.run(dlg) != QDialog.Accepted:
            return
        filename = dlg.textValue()
        target = self._destination()
        if target is not None:
            self.window.files.edit_inputs(partial(
                move_cone_file, self.window.project_state.view.root, files[filename], filename, target
            ))
