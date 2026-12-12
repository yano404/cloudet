"""Edit the current viewport's point sizes or their defaults."""

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QDoubleSpinBox, QFormLayout

from .preferences import POINT_SIZE_FIELDS


class PointSizes:
    """The same three editors used by the viewport gear and Preferences."""

    def __init__(self, view, changed, *, add_row=None):
        self.form = QFormLayout() if add_row is None else None
        add_row = self._add_form_row if add_row is None else add_row
        self.editors = {}
        labels = ("Source cloud", "Active group", "Other groups")
        for name, label in zip(POINT_SIZE_FIELDS, labels):
            editor = QDoubleSpinBox()
            editor.setRange(0.5, 20.0)
            editor.setSingleStep(0.5)
            editor.setDecimals(1)
            editor.setValue(getattr(view, name))
            editor.valueChanged.connect(lambda value, name=name: changed(**{name: value}))
            self.editors[name] = editor
            add_row(label, editor, "px")

    def _add_form_row(self, label, editor, unit):
        editor.setSuffix(f" {unit}")
        self.form.addRow(label, editor)

    def show_values(self, view):
        """Refresh the controls without saving an edit."""
        for name, editor in self.editors.items():
            with QSignalBlocker(editor):
                editor.setValue(getattr(view, name))
