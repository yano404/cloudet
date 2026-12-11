"""The settings that decide whether a Pick belongs to an existing face."""

from PySide6.QtWidgets import QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from cloudet.data.rules import RuleValues
from cloudet.gui.common.button_colours import follow_button_colours
from cloudet.gui.common.settings_draft import SettingsDraft


class PickSettings(QWidget):
    """Edit the two face routing tolerances using the shared settings draft."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.draft = SettingsDraft()
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.fields = {}
        for name, label, suffix in (("pick_same_face_mm", "Same face within", " mm"),
                                    ("pick_angle_mrad", "Same angle within", " mrad")):
            value = QDoubleSpinBox()
            value.setDecimals(3)
            value.setMaximum(999.)
            value.setSuffix(suffix)
            value.setToolTip(f"Default {getattr(RuleValues(), name):g}{suffix}")
            value.valueChanged.connect(self._changed)
            self.fields[name] = value
            form.addRow(label, value)
        layout.addLayout(form)
        actions = QHBoxLayout()
        actions.addStretch(1)
        self.defaults = QPushButton("Restore defaults")
        self.defaults.clicked.connect(lambda: self._show_values(RuleValues()))
        self.apply = QPushButton("Apply")
        self.apply.clicked.connect(lambda: window.guard(self.save, workspace="measure"))
        actions.addWidget(self.defaults)
        actions.addWidget(self.apply)
        layout.addLayout(actions)
        self.pending = QLabel()
        layout.addWidget(self.pending)
        layout.addStretch(1)
        follow_button_colours(self, writes=(self.apply,))

    def load(self, settings):
        """Display the current project's saved Pick settings."""
        self._show_values(settings.rules)
        self.draft.record(settings, self._values())
        self._changed()

    def _show_values(self, rules):
        for name, widget in self.fields.items():
            widget.setValue(getattr(rules, name))
        self._changed()

    def _values(self):
        return {"rules": {name: widget.value() for name, widget in self.fields.items()}}

    def _changed(self):
        if self.draft.saved is None:
            return
        editable = not self.window.files.read_only
        changes = self.draft.changes(self._values())
        self.apply.setEnabled(editable and bool(changes))
        self.defaults.setEnabled(editable)
        self.pending.setText(changes.pending_text())
        for widget in self.fields.values():
            widget.setEnabled(editable)

    def save(self):
        """Save only Pick's edited values and use them for subsequent Picks."""
        self.window.files.require_editable()
        changes = self.draft.changes(self._values())
        if changes:
            saved = self.window.files.save_settings_patch(self.draft.saved, changes)
            self.window.files.publish_settings(saved)
            self.load(saved)
            self.window.status("Pick settings applied.", workspace="measure")
