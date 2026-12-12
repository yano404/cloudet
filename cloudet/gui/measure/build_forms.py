"""Collect the named operands of a geometry construction, measurement, or display frame."""

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QVBoxLayout,
)

from cloudet.measure.frame import YAW_TO, is_aligned_id
from cloudet.measure.recipe_checks import build_frame_spec


def geometry_menu(choices, *, current=None, placeholder=None):
    """Present friendly operand names while returning their typed geometry choices."""
    combo = QComboBox()
    if placeholder is not None:
        combo.addItem(placeholder, None)
    for choice in choices:
        combo.addItem(choice.label, choice)
        if choice.identity == current:
            combo.setCurrentIndex(combo.count() - 1)
    return combo


def _dialog_layout(dialog, label):
    layout = QVBoxLayout(dialog)
    form = QFormLayout()
    layout.addLayout(form)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.button(QDialogButtonBox.Ok).setText(label)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    return form, buttons.button(QDialogButtonBox.Ok)


class OperationDialog(QDialog):
    """Collect operands from the shared operation definitions."""

    def __init__(self, parent, definition, choices, *, measuring):
        super().__init__(parent)
        self.setWindowTitle(definition.menu_label)
        self.definition = definition
        self.measuring = measuring
        self.name = QLineEdit()
        form, self.apply = _dialog_layout(self, "Measure" if measuring else definition.apply_label)
        form.addRow("Name", self.name)
        self.operands = {}
        for field in definition.operands:
            combo = geometry_menu((choice for choice in choices if choice.kind == field.kind), placeholder="Choose…")
            self.operands[field.key if measuring else field.step_key] = combo
            form.addRow(field.label, combo)
            combo.currentIndexChanged.connect(self._sync)
        self.scalars = {}
        for field in () if measuring else definition.scalars:
            spin = QDoubleSpinBox()
            spin.setRange(field.minimum, field.maximum)
            spin.setDecimals(field.decimals)
            spin.setSingleStep(field.step)
            spin.setSuffix(field.suffix)
            spin.setValue(field.default)
            self.scalars[field.step_key] = spin
            form.addRow(field.label, spin)
        if not measuring and definition.hint:
            hint = QLabel(definition.hint)
            hint.setWordWrap(True)
            form.addRow(hint)
        self.name.textChanged.connect(self._sync)
        self._sync()

    def _sync(self):
        self.apply.setEnabled(bool(self.name.text().strip()) and all(combo.currentData() is not None
                                                                  for combo in self.operands.values()))

    def values(self):
        """Get the name and the selected operands in recipe field order."""
        return self.name.text(), {key: combo.currentData() for key, combo in self.operands.items()}, {
            key: spin.value() for key, spin in self.scalars.items()
        }


class DisplayFrameDialog(QDialog):
    """Choose the axis and origin of a display coordinate system."""

    def __init__(self, parent, choices, existing=None):
        super().__init__(parent)
        self.setWindowTitle("Define assembly axes")
        form, self.apply = _dialog_layout(self, "Apply")
        existing = existing or {}
        choices = tuple(choice for choice in choices if not is_aligned_id(choice.identity))
        self.enabled = QCheckBox("Use a display frame")
        self.enabled.setChecked(bool(existing))
        self.axis = geometry_menu((choice for choice in choices if choice.kind == "line"), current=existing.get("axis"),
                                  placeholder="Choose…")
        self.origin = geometry_menu((choice for choice in choices if choice.kind == "point"),
                                    current=existing.get("origin"), placeholder="Choose…")
        self.reverse = QCheckBox("Reverse Z")
        self.reverse.setChecked(existing.get("flip_z", False))
        self.yaw = geometry_menu((choice for choice in choices if choice.kind in ("plane", "line")),
                                 current=existing.get("yaw_line") or existing.get("yaw_plane"), placeholder="None")
        self.heading = QComboBox()
        for axis in YAW_TO:
            self.heading.addItem(axis.upper(), axis)
        self.heading.setCurrentIndex(max(0, self.heading.findData(existing.get("yaw_to"))))
        form.addRow(self.enabled)
        form.addRow("Z axis", self.axis)
        form.addRow("Origin", self.origin)
        form.addRow(self.reverse)
        yaw_layout = QHBoxLayout()
        yaw_layout.addWidget(self.yaw)
        yaw_layout.addWidget(self.heading)
        form.addRow("Turn a line or plane toward", yaw_layout)
        self.enabled.toggled.connect(self._sync)
        for combo in (self.axis, self.origin, self.yaw):
            combo.currentIndexChanged.connect(self._sync)
        self._sync()

    def _sync(self):
        enabled = self.enabled.isChecked()
        for widget in (self.axis, self.origin, self.yaw, self.reverse):
            widget.setEnabled(enabled)
        self.heading.setEnabled(enabled and self.yaw.currentData() is not None)
        self.apply.setEnabled(not enabled or (self.axis.currentData() is not None and self.origin.currentData() is not None))

    def frame(self, bind):
        """Build the frame specification using the chosen operand identities."""
        if not self.enabled.isChecked():
            return None
        yaw = self.yaw.currentData()
        return build_frame_spec(axis=bind(self.axis.currentData()), origin=bind(self.origin.currentData()),
                                flip_z=self.reverse.isChecked(), yaw_to=self.heading.currentData() if yaw else None,
                                yaw_kind=yaw.kind if yaw else None, yaw_ref=bind(yaw) if yaw else None)
