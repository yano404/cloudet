"""Collect project object and face names with the shared dialog entry point."""

from PySide6.QtWidgets import QDialog, QInputDialog


def ask_text(window, title, label, value=""):
    """Return the entered text, or None if the dialog was dismissed."""
    dialog = QInputDialog(window)
    dialog.setWindowTitle(title)
    dialog.setLabelText(label)
    dialog.setTextValue(value)
    return dialog.textValue() if window.run_dialog(dialog) == QDialog.Accepted else None


def ask_item(window, title, label, items):
    """Return one of the displayed alternatives, or None if dismissed."""
    dialog = QInputDialog(window)
    dialog.setWindowTitle(title)
    dialog.setLabelText(label)
    dialog.setComboBoxItems(list(items))
    dialog.setComboBoxEditable(False)
    return dialog.textValue() if window.run_dialog(dialog) == QDialog.Accepted else None


def ask_new_face(window, objects):
    """Choose the object's identity and a name for its new face."""
    choices = {f"{obj.name} ({obj.id})": obj.id for obj in objects.objects}
    choices["Unassigned"] = None
    owner = ask_item(window, "New face", "Object:", choices) if objects.objects else "Unassigned"
    if owner is None:
        return None
    name = ask_text(window, "New face", "Face name:")
    return (choices[owner], name.strip()) if name and name.strip() else None
