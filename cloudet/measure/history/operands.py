"""Choices offered when editing a saved Measure operation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TargetChoice:
    """One destination identified independently of its display name."""

    identity: str | None
    label: str


@dataclass(frozen=True)
class TimelineOperand:
    """One named role with its possible replacements or an editable name."""

    location: tuple
    label: str
    choices: tuple = ()
    text: str | None = None
    selected: tuple[str, ...] | None = None
