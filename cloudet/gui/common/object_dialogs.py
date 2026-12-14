"""Collect project object and face names with the shared dialog entry point."""

from collections import Counter
from typing import NamedTuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMessageBox, QVBoxLayout,
)



def ask_text(window, title, label, value="", *, write_button=None, empty_hint="Enter a name"):
    """Return the entered text, or None if the dialog was dismissed."""
    dialog = QInputDialog(window)
    dialog.setWindowTitle(title)
    dialog.setLabelText(label)
    dialog.setTextValue(value)
    if write_button is not None:
        dialog.setOkButtonText(write_button)
        buttons = dialog.findChild(QDialogButtonBox)
        confirm = buttons.button(QDialogButtonBox.Ok)
        hint = QLabel(empty_hint)
        layout = dialog.layout()
        layout.insertWidget(layout.indexOf(buttons), hint)

        def validate(text):
            blank = not text.strip()
            hint.setText(empty_hint if blank else "")
            confirm.setEnabled(not blank)

        dialog.textValueChanged.connect(validate)
        validate(value)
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


def choose_face_destination(window, faces, *, title="Move points to", prompt="Destination face"):
    """Ask which face should receive the chosen points."""
    choice = choose_destination(window, title, prompt, face_options(faces), {})
    return choice.identity if choice is not None else None


def choose_object_destination(window, scopes, blocked):
    """Offer each object, explaining any name conflict before it can be chosen."""
    options = _distinct_destinations([
        (Destination(scope.identity, scope.name), f"Object: {scope.name} [{scope.identity}]")
        for scope in scopes
    ])
    return choose_destination(window, "Move face to another object", "Destination object", options, blocked)


def choose_destination(window, title, prompt, options, blocked=None, *, confirm="Move"):
    """Choose one available project entry, leaving blocked entries visible."""
    blocked = blocked or {}
    first = next((choice for choice in options if choice.identity not in blocked), None)
    if first is None:
        return None
    dialog = QInputDialog(window)
    dialog.setWindowTitle(title)
    dialog.setLabelText(prompt)
    dialog.setComboBoxItems([option.label for option in options])
    dialog.setOkButtonText(confirm)
    combo = dialog.findChild(QComboBox)
    if blocked:
        model = combo.model()
        for index, option in enumerate(options):
            if option.identity in blocked:
                row = model.item(index)
                row.setEnabled(False)
                row.setToolTip(blocked[option.identity])
    combo.setCurrentIndex(options.index(first))
    if window.dialogs.run(dialog) == QDialog.Accepted:
        index = combo.currentIndex()
        if index >= 0 and options[index].identity not in blocked:
            return options[index]
    return None


def confirm_delete_face(window, title):
    """Confirm removal of a face and explain what happens to its observations."""
    dialog = QMessageBox(QMessageBox.Warning, "Delete face",
                         f"Delete {title}? Its photogrammetry points will be unassigned and its Mark planes "
                         "will be unlinked. Sticker observations are kept.",
                         QMessageBox.Yes | QMessageBox.Cancel, window)
    dialog.button(QMessageBox.Yes).setText("Delete")
    dialog.setDefaultButton(QMessageBox.Cancel)
    return window.dialogs.run(dialog) == QMessageBox.Yes


def choose_destinations(window, title, prompt, options, selected):
    """Let the operator confirm an ordered set of existing project entries."""
    dialog = QDialog(window)
    dialog.setWindowTitle(title)
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel(prompt))
    choices = QListWidget()
    for option in options:
        row = QListWidgetItem(option.label)
        row.setData(Qt.UserRole, option.identity)
        row.setCheckState(Qt.Checked if option.identity in selected else Qt.Unchecked)
        choices.addItem(row)
    layout.addWidget(choices)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.button(QDialogButtonBox.Ok).setText("Apply")
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)

    def checked():
        return tuple(choices.item(index).data(Qt.UserRole) for index in range(choices.count())
                     if choices.item(index).checkState() == Qt.Checked)

    def update_apply(_item=None):
        buttons.button(QDialogButtonBox.Ok).setEnabled(bool(checked()))

    choices.itemChanged.connect(update_apply)
    update_apply()
    return checked() if window.dialogs.run(dialog) == QDialog.Accepted else None
