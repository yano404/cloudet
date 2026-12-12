"""Collect project object and face names with the shared dialog entry point."""

from collections import Counter
from typing import NamedTuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QHeaderView, QInputDialog, QLabel,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from cloudet.gui.common.button_colours import mark_as_writing


def ask_text(window, title, label, value="", *, write_button=None):
    """Return the entered text, or None if the dialog was dismissed."""
    dialog = QInputDialog(window)
    dialog.setWindowTitle(title)
    dialog.setLabelText(label)
    dialog.setTextValue(value)
    if write_button is not None:
        dialog.setOkButtonText(write_button)
        buttons = dialog.findChild(QDialogButtonBox)
        mark_as_writing(buttons.button(QDialogButtonBox.Ok))
    return dialog.textValue() if window.dialogs.run(dialog) == QDialog.Accepted else None


class Destination(NamedTuple):
    """A choice of project entity, including the explicit Unassigned choice."""

    identity: str | None
    label: str


def _distinct_destinations(choices):
    labels = [option.label for option, _ in choices]
    counts = Counter(labels)
    reserved_labels = set(labels)
    options = []
    for option, qualified in choices:
        identity, label = option
        if counts[label] > 1:
            label = qualified
            while label in reserved_labels:
                label = f"[{identity}] {label}"
            reserved_labels.add(label)
        options.append(Destination(identity, label))
    return options


def face_options(faces):
    """Pair display labels with face IDs, spelling out scope for ambiguous names."""
    choices = []
    for owner, face in faces:
        name = owner.name if owner is not None else "Unassigned"
        scope = f"Object: {name}" if owner is not None else name
        choices.append((Destination(face.id, f"{name} › {face.name}"),
                        f"{scope} · Face: {face.name} [{face.id}]"))
    return _distinct_destinations(choices)


def object_options(objects):
    """List object IDs and the option to leave the face unassigned."""
    choices = [(Destination(obj.id, obj.name), f"{obj.name} [{obj.id}]") for obj in objects]
    choices.append((Destination(None, "Unassigned"), "Unassigned (no object)"))
    return _distinct_destinations(choices)


def ask_destination(window, title, label, options):
    """Return the selected entity choice, or None when the dialog is dismissed."""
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
    if window.dialogs.run(dialog) != QDialog.Accepted:
        return None
    return options[choices.currentIndex()]


def ask_new_face(window, objects):
    """Choose the object's identity and a name for its new face."""
    options = object_options(objects.objects)
    target = ask_destination(window, "New face", "Object:", options) if objects.objects else options[0]
    if target is None:
        return None
    name = ask_text(window, "New face", "Face name:")
    return (target.identity, name.strip()) if name and name.strip() else None


def ask_mark_planes(window, selection):
    """Return the chosen face IDs for the saved planes, or None on cancellation."""
    dialog = _MarkPlanesDialog(window, selection.marks, selection.objects.faces(), selection.previous)
    return dialog.assignments() if window.dialogs.run(dialog) == QDialog.Accepted else None


class _MarkPlanesDialog(QDialog):
    def __init__(self, parent, marks, faces, assignments):
        super().__init__(parent)
        self.setWindowTitle("Mark planes")
        self.resize(790, 500)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Choose the object face for each Mark plane. Leave it at — to leave the plane unused."))
        self.table = QTableWidget(len(marks), 3)
        self.table.setHorizontalHeaderLabels(["Mark plane", "Stickers on the plane", "Object face"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.choices = {}
        faces = tuple(faces)
        options = face_options(faces)
        assigned = {face.id for owner, face in faces if owner is not None}
        for row, mark in enumerate(marks):
            label = f"{mark.scan} › {mark.plane or f'p{mark.plane_id}'}"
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
