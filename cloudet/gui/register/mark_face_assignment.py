"""Choose one object face per Mark plane."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QHeaderView, QLabel, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)


class MarkFacesDialog(QDialog):
    def __init__(self, parent, marks, faces, assignments):
        super().__init__(parent)
        self.setWindowTitle("Mark faces")
        self.resize(790, 500)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Choose the object face for each Mark plane. Leave it at — to leave the plane unused."))
        self.table = QTableWidget(len(marks), 3)
        self.table.setHorizontalHeaderLabels(["Mark face", "Stickers on the plane", "Object face"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.choices = {}
        for row, mark in enumerate(marks):
            label = f"{mark.scan} › {mark.group or mark.group_id} › plane {mark.plane_index}"
            for col, value in enumerate((label, ", ".join(mark.markers) or "—")):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                item.setToolTip(value)
                self.table.setItem(row, col, item)
            combo = QComboBox()
            combo.addItem("—", None)
            current = assignments.get(mark.key)
            for obj, face in faces:
                if obj is not None or current == face.id:
                    combo.addItem(f"{obj.name if obj else 'Unassigned'} › {face.name}", face.id)
            combo.setCurrentIndex(max(0, combo.findData(current)))
            self.choices[mark.key] = combo
            self.table.setCellWidget(row, 2, combo)
        layout.addWidget(self.table)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def assignments(self):
        return {key: combo.currentData() for key, combo in self.choices.items()}
