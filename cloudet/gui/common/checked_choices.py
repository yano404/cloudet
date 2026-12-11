"""Choose IDs from a labelled list."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QListWidget, QListWidgetItem, QVBoxLayout


class CheckedChoices(QDialog):
    """Edit a set of checked choices without relying on the display names as IDs."""

    def __init__(self, parent, title, choices, selected):
        super().__init__(parent)
        self.setWindowTitle(title)
        layout = QVBoxLayout(self)
        self.items = QListWidget()
        layout.addWidget(self.items)
        selected = set(selected)
        for key, label in choices:
            item = QListWidgetItem(label, self.items)
            item.setData(Qt.UserRole, key)
            item.setCheckState(Qt.Checked if key in selected else Qt.Unchecked)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_keys(self):
        """Return the checked IDs in display order."""
        return tuple(item.data(Qt.UserRole)
                     for index in range(self.items.count())
                     if (item := self.items.item(index)).checkState() == Qt.Checked)
