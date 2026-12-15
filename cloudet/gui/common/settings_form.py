"""Build project settings editors and keep their changes separate from the saved values."""

from dataclasses import dataclass, replace
from enum import Enum, auto

from PySide6.QtWidgets import QDoubleSpinBox, QSpinBox

from cloudet.data.settings import CloudetSettings, with_registration_changes


class SettingsRefresh(Enum):
    """State that needs rereading after a settings save."""

    VALUES = auto()
    REGISTRATION = auto()
    INPUTS = auto()


@dataclass(frozen=True)
class SettingsPatch:
    """Field edits grouped by the settings section they belong to."""

    sections: dict[str, dict]

    def __bool__(self):
        return any(self.sections.values())

    def pending_text(self):
        """Describe how many edits are waiting to be applied."""
        count = sum(map(len, self.sections.values()))
        return f"{count} changed, not applied" if count else ""

    def apply(self, settings: CloudetSettings) -> CloudetSettings:
        """Apply just the edited fields to the supplied settings."""
        updated = {}
        for section, changes in self.sections.items():
            if changes:
                current = getattr(settings, section)
                updated[section] = (with_registration_changes(current, changes) if section == "registration"
                                    else replace(current, **changes))
        return replace(settings, **updated)


class SettingsDraft:
    """Remember the displayed values separately from the saved settings record."""

    def __init__(self):
        self.saved = None
        self._displayed = {}

    def record(self, settings: CloudetSettings, values):
        """Make the visible representation the new baseline for detecting edits."""
        self.saved = settings
        self._displayed = {section: dict(fields) for section, fields in values.items()}

    def changes(self, values):
        """Find any values edited since the form was loaded."""
        changes = {}
        for section, baseline in self._displayed.items():
            changes[section] = {name: value for name, value in values[section].items() if value != baseline[name]}
        return SettingsPatch(changes)


@dataclass(frozen=True)
class AppliedSettings:
    """The fields written and the effective records before and after the save."""

    patch: SettingsPatch
    before: CloudetSettings
    saved: CloudetSettings


class SettingsForm:
    """Share draft loading, restoring, pending feedback and permission checks."""

    def __init__(self, files, read, fill, apply_button, pending_label, *, editable_controls=()):
        self.files = files
        self.read = read
        self.fill = fill
        self.apply_button = apply_button
        self.pending_label = pending_label
        self.editable_controls = editable_controls
        self.draft = SettingsDraft()
        self.apply_button.setEnabled(False)

    def load(self, settings):
        """Populate the form and start from these saved values."""
        self.fill(settings)
        self.draft.record(settings, self.read())
        self.changed()

    def restore(self, defaults=None):
        """Display defaults as edits that still need applying."""
        self.fill(CloudetSettings() if defaults is None else defaults)
        self.changed()

    def changed(self):
        """Update Apply and pending feedback using the current write permissions."""
        patch = self.draft.changes(self.read())
        editable = not self.files().read_only
        self.apply_button.setEnabled(editable and bool(patch))
        self.pending_label.setText(patch.pending_text())
        for control in self.editable_controls:
            control.setEnabled(editable)
        return patch

    def save(self, *, baseline=None, validate=None, warn=None):
        """Write this form's patch against the supplied or loaded settings."""
        files = self.files()
        files.require_editable()
        patch = self.draft.changes(self.read())
        before = self.draft.saved if baseline is None else baseline
        saved = files.save_settings_patch(before, patch, validate=validate, warn=warn)
        return AppliedSettings(patch, before, saved)


def decimal_spin_box(value=0.0, *, bounds=(0.0, 1e6), step=0.1, decimals=3,
                     tooltip="", editor_type=QDoubleSpinBox):
    """Build a decimal editor with the given precision, bounds and increment."""
    editor = editor_type()
    editor.setDecimals(decimals)
    editor.setRange(*bounds)
    editor.setSingleStep(step)
    editor.setValue(value)
    if tooltip:
        editor.setToolTip(tooltip)
    return editor


def integer_spin_box(value=0, *, bounds=(0, 100_000_000), tooltip=""):
    """Build an integer editor for a bounded count."""
    editor = QSpinBox()
    editor.setRange(*bounds)
    editor.setValue(int(value))
    if tooltip:
        editor.setToolTip(tooltip)
    return editor
