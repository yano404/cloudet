"""Apply explicit changes to device names and membership."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QInputDialog, QListWidget, QListWidgetItem, QVBoxLayout

from cloudet.gui.common.errors import UserError
from cloudet.register.position_edits import edit_position, move_cone_file, move_scans


class PositionEdits:
    """Read the current selection and submit the chosen project edit."""

    def __init__(self, window, positions):
        self.win = window
        self.positions = positions

    def rename(self, pid, name):
        """Validate and save the name of an existing position."""
        self.win.files.require_editable()
        old = self.win.project_state.view.scans.position_name(pid)
        if not name.strip():
            self.positions.card.name_editor.setText(old)
            self.positions.refresh()
        elif name.strip() != old:
            edit_position(self.win.project_state.view.root, pid, name.strip())
            self.win.files.inputs_changed()
        else:
            self.positions.card.name_editor.setText(old)

    def new_position(self):
        """Ask for a name and create a position with no measurements."""
        self.win.files.require_editable()
        dlg = QInputDialog(self.win)
        dlg.setWindowTitle("New position")
        dlg.setLabelText("Name:")
        if self.win.run_dialog(dlg) == QDialog.Accepted and dlg.textValue().strip():
            key = edit_position(self.win.project_state.view.root, None, dlg.textValue().strip())
            self.win.files.inputs_changed()
            self.positions.tree.setCurrentItem(self.positions.nodes.get(("position", key)))

    def _destination(self):
        dlg = QInputDialog(self.win)
        dlg.setWindowTitle("Move to position")
        dlg.setLabelText("Device position:")
        choices = {f"{p.name} ({p.id[:12]})": p.id for p in self.win.project_state.view.scans.positions}
        choices["Not in a position"] = ""
        dlg.setComboBoxItems(list(choices))
        if self.win.run_dialog(dlg) == QDialog.Accepted:
            return choices[dlg.textValue()]
        return None

    def move_selected(self):
        """Move the selected scan or cone file to the chosen position."""
        self.win.files.require_editable()
        item = self.positions.tree.currentItem()
        key = item.data(0, Qt.UserRole) if item else None
        if not key or key[0] not in ("scan", "cone file"):
            raise UserError("Select a scan or a cone file to move.")
        target = self._destination()
        if target is None:
            return
        if key[0] == "scan":
            move_scans(self.win.project_state.view.root, target, [key[1]])
        else:
            move_cone_file(self.win.project_state.view.root, key[1], key[2], target)
        self.win.files.inputs_changed()

    def change_scans(self, pid):
        """Choose the complete set of scans belonging to this position."""
        self.win.files.require_editable()
        dlg = QDialog(self.win)
        dlg.setWindowTitle("Scans measured at this position")
        layout = QVBoxLayout(dlg)
        choices = QListWidget()
        layout.addWidget(choices)
        for scan in self.win.project_state.view.scans:
            item = QListWidgetItem(scan.id, choices)
            item.setCheckState(Qt.Checked if scan.position_key == pid else Qt.Unchecked)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        if self.win.run_dialog(dlg) == QDialog.Accepted:
            ids = [choices.item(i).text() for i in range(choices.count()) if choices.item(i).checkState() == Qt.Checked]
            move_scans(self.win.project_state.view.root, pid, ids, replace_members=True)
            self.win.files.inputs_changed()

    def change_cones(self, pid):
        """Choose a cone file from the position and move it."""
        self.win.files.require_editable()
        dlg = QInputDialog(self.win)
        dlg.setWindowTitle("Cone file at this position")
        dlg.setLabelText("Select a file to move:")
        files = {name: key for key, name in self.positions.membership.files if key == pid}
        if not files:
            raise UserError("Select a cone file in the tree or import a new file.")
        dlg.setComboBoxItems(list(files))
        if self.win.run_dialog(dlg) != QDialog.Accepted:
            return
        filename = dlg.textValue()
        target = self._destination()
        if target is not None:
            move_cone_file(self.win.project_state.view.root, files[filename], filename, target)
            self.win.files.inputs_changed()
