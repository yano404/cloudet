"""Select photogrammetry points and move them in one edit."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QHeaderView, QHBoxLayout,
                               QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from cloudet.gui.common.object_dialogs import face_options


class MovePhotoDialog(QDialog):
    def __init__(self, parent, photo, objects, selected, new_face):
        super().__init__(parent)
        self.setWindowTitle("Move photogrammetry points to a face")
        self.resize(740, 510)
        box = QVBoxLayout(self)
        assigned = {name: face.name for _, face in objects.faces() for name in face.photo}
        box.addWidget(QLabel(f"Points not in a face: {sum(p.name not in assigned for p in photo)} of {len(photo)}."))
        self.table = QTableWidget(len(photo), 6)
        self.table.setHorizontalHeaderLabels(["Move", "Point", "x", "y", "z", "Face now"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.table)
        self.names = []
        for i, p in enumerate(photo):
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
            check.setCheckState(Qt.Checked if p.name in selected else Qt.Unchecked)
            self.table.setItem(i, 0, check)
            self.names.append(p.name)
            values = (p.name, *[f"{x:g}" for x in p.xyz], assigned.get(p.name, "—"))
            for j, value in enumerate(values, 1):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(i, j, item)
        row = QHBoxLayout()
        row.addWidget(QLabel("To face"))
        self.faces = QComboBox()
        row.addWidget(self.faces, 1)
        button = QPushButton("New face…")
        button.clicked.connect(lambda: self.add_face(new_face))
        row.addWidget(button)
        box.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.move = buttons.addButton("Move", QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        self.table.itemChanged.connect(self.update_button)
        self.faces.currentIndexChanged.connect(self.update_button)
        self.fill_faces(objects)
        if selected:
            self.table.scrollToItem(self.table.item(next(i for i, name in enumerate(self.names) if name in selected), 0))

    def fill_faces(self, objects, chosen=None):
        self.faces.clear()
        for identity, name in face_options(objects.faces()):
            self.faces.addItem(name, identity)
        if chosen:
            self.faces.setCurrentIndex(self.faces.findData(chosen))
        self.update_button()

    def add_face(self, new_face):
        objects, chosen = new_face()
        self.fill_faces(objects, chosen)

    def selected(self):
        return tuple(name for i, name in enumerate(self.names) if self.table.item(i, 0).checkState() == Qt.Checked)

    def update_button(self):
        count = len(self.selected())
        self.move.setText(f"Move {count} point" + ("" if count == 1 else "s"))
        self.move.setEnabled(count > 0 and self.faces.currentData() is not None)
