"""Edit the rules for finding faces and deciding when they need inspection."""

from PySide6.QtWidgets import QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget

from cloudet.data.rules import RuleValues
from cloudet.gui.common.button_colours import follow_button_colours
from cloudet.gui.common.settings_draft import SettingsDraft


class PickSettings(QWidget):
    """Use the shared settings draft for the Measure rules."""

    def __init__(self, window, changed=None):
        super().__init__()
        self.window = window
        self.changed = changed
        self.draft = SettingsDraft()
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.fields = {}
        for name, label, suffix, upper in (
            ("pick_same_face_mm", "Same face within", " mm", 999.),
            ("pick_angle_mrad", "Same angle within", " mrad", 999.),
            ("inspect_scan_offset_mm", "Inspect a scan if its difference exceeds", " mm", 999.),
            ("inspect_scan_p", "and its probability is below", "", 1.),
            ("inspect_scan_faces", "Open Register when a scan is off on at least", " faces", 999),
            ("inspect_patch_fraction", "Inspect a patch if its fraction exceeds", "", 1.),
            ("inspect_patch_height_mm", "and its height exceeds", " mm", 999.),
            ("inspect_split_sigma", "Separate if position and tilt both exceed", " σ", 999.),
        ):
            if isinstance(upper, int):
                value = QSpinBox()
                value.setMinimum(1)
            else:
                value = QDoubleSpinBox()
                value.setDecimals(3)
            value.setMaximum(upper)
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
        """Save only the edited Measure rules."""
        self.window.files.require_editable()
        changes = self.draft.changes(self._values())
        if changes:
            saved = self.window.files.save_settings_patch(self.draft.saved, changes)
            self.window.files.publish_settings(saved)
            self.load(saved)
            if self.changed is not None:
                self.changed()
            self.window.status("Measure settings applied.", workspace="measure")
