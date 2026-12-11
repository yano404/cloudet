"""Identify the adjustment used for a set of measurements."""

from dataclasses import dataclass

from cloudet.data.files import content_digest
from cloudet.data.registration_files import transforms_path
from cloudet.register.solution_store import solution_names


@dataclass(frozen=True)
class SurveySolution:
    """The result identity and, when selected by adjustment, its file suffix."""

    identity: str
    suffix: str | None


def adjustment_suffix(project, selection):
    """Resolve a displayed adjustment name to the suffix of its files."""
    if not selection:
        return ""
    return next((suffix for suffix, label in solution_names(project).items() if label == selection), selection)


def identify_adjustment(project, suffix, registration, reads):
    """Identify a saved adjustment using the same bytes already read by its caller."""
    identity = registration.get("adjustment_id")
    if not identity:
        identity = content_digest(reads[transforms_path(project, suffix).resolve()])
    return SurveySolution(identity, suffix)
