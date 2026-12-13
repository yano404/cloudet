"""Identify the adjustment used for a set of measurements."""

from dataclasses import dataclass

from cloudet.data.files import content_digest
from cloudet.data.formats import TRANSFORMS
from cloudet.data.photogrammetry import photogrammetry_path
from cloudet.data.records import read_record
from cloudet.data.registration_files import transforms_path
from cloudet.data.solution_catalogue import solution_names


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


def photogrammetry_frame_version(project, suffix, registration, reads):
    """Identify the input that defined this adjustment's photogrammetry axes."""
    if (registration.get("reference") or {}).get("kind") != "photogrammetry":
        return None
    photo = photogrammetry_path(project).relative_to(project).as_posix()
    version = (registration.get("observation_versions") or {}).get(photo)
    if version:
        return version
    recorded = transforms_path(project, suffix).resolve()
    if recorded not in reads:
        return None
    inputs = read_record(recorded, TRANSFORMS, contents=reads[recorded])["inputs"]
    return next((item["digest"] for item in inputs if item["path"] == photo and item.get("present", True)), None)
