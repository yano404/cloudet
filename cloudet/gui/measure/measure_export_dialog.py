"""Mark which evaluated quantities to include in a Measure export."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QListWidget, QListWidgetItem, QVBoxLayout


class MeasureExportDialog(QDialog):
    """Offer only evaluated dimensions and constructions in the export."""

    def __init__(self, parent, rows, earlier=()):
        super().__init__(parent)
        self.setWindowTitle("Export Measure results")
        layout = QVBoxLayout(self)
        hint = QLabel("Mark the items to include. With no items marked, only distances and angles are exported.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.items = QListWidget()
        for row in rows:
            item = QListWidgetItem(f"{row.name} · {row.kind}", self.items)
            item.setData(Qt.UserRole, row.identity)
            item.setCheckState(Qt.Checked if row.identity in earlier else Qt.Unchecked)
        layout.addWidget(self.items)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Choose file…")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def marked(self):
        """Return the explicitly marked quantity IDs in display order."""
        return tuple(self.items.item(index).data(Qt.UserRole) for index in range(self.items.count())
                     if self.items.item(index).checkState() == Qt.Checked)
