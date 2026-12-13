"""Edit the rules for finding faces and deciding when they need inspection."""

from PySide6.QtWidgets import QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget

from cloudet.data.rules import RuleValues
from cloudet.data.settings import CloudetSettings
from cloudet.gui.common.button_colours import follow_button_colours
from cloudet.gui.common.settings_draft import SettingsForm


class PickSettings(QWidget):
    """Use the shared settings draft for the Measure rules."""

    def __init__(self, window, changed=None):
        super().__init__()
        self.window = window
        self.changed = changed
        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.fields = {}
        for name, label, suffix, upper in (
            ("pick_same_face_mm", "Same face within", " mm", 999.),
            ("pick_angle_mrad", "Same angle within", " mrad", 999.),
            ("inspect_scan_offset_mm", "Inspect a scan if its difference exceeds", " mm", 999.),
            ("inspect_scan_p", "and its probability is below", "", 1.),
            ("inspect_scan_faces", "Group a scan's findings at", " faces", 999),
            ("inspect_patch_fraction", "Inspect a patch if its fraction exceeds", "", 1.),
            ("inspect_patch_height_mm", "and its height exceeds", " mm", 999.),
            ("inspect_opening_mm", "Split if opening − 2σ exceeds", " mm", 999.),
        ):
            if isinstance(upper, int):
                value = QSpinBox()
                value.setMinimum(1)
            else:
                value = QDoubleSpinBox()
                value.setDecimals(3)
            value.setMaximum(upper)
            value.setSuffix(suffix)
            tip = f"Default {getattr(RuleValues(), name):g}{suffix}"
            if name == "inspect_opening_mm":
                tip += "\nThe uncertainty covers the fit from sampled points, without a surface roughness term."
            value.setToolTip(tip)
            value.valueChanged.connect(self._changed)
            self.fields[name] = value
            caption = QLabel(label)
            caption.setBuddy(value)
            caption.setWordWrap(True)
            form.addRow(caption, value)
        layout.addLayout(form)
        actions = QHBoxLayout()
        actions.addStretch(1)
        self.defaults = QPushButton("Restore defaults")
        self.defaults.clicked.connect(lambda: self.form.restore(CloudetSettings()))
        self.apply = QPushButton("Apply")
        self.apply.clicked.connect(lambda: window.guard(self.save, workspace="measure"))
        actions.addWidget(self.defaults)
        actions.addWidget(self.apply)
        layout.addLayout(actions)
        self.pending = QLabel()
        layout.addWidget(self.pending)
        layout.addStretch(1)
        follow_button_colours(self, writes=(self.apply,))
        self.form = SettingsForm(lambda: window.files, self._values, self._show_values, self.apply, self.pending,
                                 editable_controls=(self.defaults, *self.fields.values()))

    def load(self, settings):
        """Display the current project's saved Pick settings."""
        self.form.load(settings)

    def _show_values(self, settings):
        for name, widget in self.fields.items():
            widget.setValue(getattr(settings.rules, name))

    def _values(self):
        return {"rules": {name: widget.value() for name, widget in self.fields.items()}}

    def _changed(self):
        self.form.changed()

    def save(self):
        """Save only the edited Measure rules."""
        if self.form.draft.changes(self._values()):
            saved = self.form.save().saved
            self.window.files.publish_settings(saved)
            self.load(saved)
            if self.changed is not None:
                self.changed()
            self.window.status("Measure settings applied.", workspace="measure")
