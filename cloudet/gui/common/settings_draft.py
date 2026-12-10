"""Describe edited setting fields separately from their saved project values."""

from dataclasses import dataclass, replace
from enum import Enum, auto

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
