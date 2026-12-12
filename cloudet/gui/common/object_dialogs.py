"""Collect project object and face names with the shared dialog entry point."""

from collections import Counter

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QHeaderView, QInputDialog, QLabel,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)


def ask_text(window, title, label, value=""):
    """Return the entered text, or None if the dialog was dismissed."""
    dialog = QInputDialog(window)
    dialog.setWindowTitle(title)
    dialog.setLabelText(label)
    dialog.setTextValue(value)
    return dialog.textValue() if window.dialogs.run(dialog) == QDialog.Accepted else None


def ask_item(window, title, label, items):
    """Return one of the displayed alternatives, or None if dismissed."""
    dialog = QInputDialog(window)
    dialog.setWindowTitle(title)
    dialog.setLabelText(label)
    dialog.setComboBoxItems(list(items))
    dialog.setComboBoxEditable(False)
    return dialog.textValue() if window.dialogs.run(dialog) == QDialog.Accepted else None


def face_options(faces):
    """Pair display labels with face IDs, spelling out scope for ambiguous names."""
    faces = tuple(faces)
    labels = [f"{owner.name if owner is not None else 'Unassigned'} › {face.name}"
              for owner, face in faces]
    counts = Counter(labels)
    reserved_labels = set(labels)
    options = []
    for (owner, face), label in zip(faces, labels):
        if counts[label] > 1:
            scope = f"Object: {owner.name}" if owner is not None else "Unassigned"
            label = f"{scope} · Face: {face.name} [{face.id}]"
            while label in reserved_labels:
                label = f"Face {face.id}: {label}"
            reserved_labels.add(label)
        options.append((face.id, label))
    return options


def ask_face(window, title, label, options):
    """Return the face ID stored on the selected row."""
    dialog = QDialog(window)
    dialog.setWindowTitle(title)
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel(label))
    choices = QComboBox(dialog)
    for identity, name in options:
        choices.addItem(name, identity)
    layout.addWidget(choices)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    return choices.currentData() if window.dialogs.run(dialog) == QDialog.Accepted else None


def ask_new_face(window, objects):
    """Choose the object's identity and a name for its new face."""
    choices = {obj.name: obj.id for obj in objects.objects}
    choices["Unassigned"] = None
    owner = ask_item(window, "New face", "Object:", choices) if objects.objects else "Unassigned"
    if owner is None:
        return None
    name = ask_text(window, "New face", "Face name:")
    return (choices[owner], name.strip()) if name and name.strip() else None


def ask_mark_faces(window, selection):
    """Return the chosen face IDs for the saved planes, or None on cancellation."""
    dialog = _MarkFacesDialog(window, selection.marks, selection.objects.faces(), selection.previous)
    return dialog.assignments() if window.dialogs.run(dialog) == QDialog.Accepted else None


class _MarkFacesDialog(QDialog):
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
        faces = tuple(faces)
        options = face_options(faces)
        assigned = {face.id for owner, face in faces if owner is not None}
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
            for identity, name in options:
                if identity in assigned or current == identity:
                    combo.addItem(name, identity)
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
