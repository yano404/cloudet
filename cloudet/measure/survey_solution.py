"""Identify the adjustment used for a set of measurements."""

from dataclasses import dataclass
from pathlib import Path
import re

from cloudet.data.survey.paths import SURVEY_RESULTS
from cloudet.data.formats import TRANSFORMS
from cloudet.data.photogrammetry import photogrammetry_path
from cloudet.data.records import read_record
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.registration_files import load_registration, registration_identity, transforms_path
from cloudet.data.solution_catalogue import saved_solution_identity, solution_doc, solution_names
from cloudet.data.solutions import load_solutions
from cloudet.measure.measurement_errors import InvalidMeasurement

RESULT_ID = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class SurveySolution:
    """The result identity and, when selected by adjustment, its file suffix."""

    identity: str
    suffix: str | None


def result_path(project, identity):
    """Locate the measured result named by one adjustment identity."""
    if not isinstance(identity, str) or RESULT_ID.fullmatch(identity) is None:
        raise InvalidMeasurement(f"invalid solution ID {identity!r}")
    return Path(project) / SURVEY_RESULTS / f"{identity}.json"


def identify_adjustment(project, suffix, registration, reads):
    """Identify a saved adjustment using the same bytes already read by its caller."""
    contents = reads.get(transforms_path(project, suffix).resolve())
    return SurveySolution(registration_identity(project, registration, suffix, contents=contents), suffix)


def resolve_survey_solution(project, selection):
    """Resolve the same explicit solution aliases for Build, Export and comparison."""
    active = active_adjustment_id(project, load_registration(project))
    if not selection:
        if active is None:
            raise InvalidMeasurement("there is no solution in use")
        return SurveySolution(active, "")
    entries = load_solutions(project)
    if selection.startswith("#") and selection[1:] in {entry.id for entry in entries}:
        suffix = selection[1:]
        return SurveySolution(registration_identity(project, solution_doc(project, suffix), suffix), suffix)
    candidates = _survey_aliases(project, selection, active, entries)
    if len(candidates) > 1:
        raise InvalidMeasurement(f"Ambiguous solution {selection!r}. Specify its saved solution number with #.")
    if not candidates:
        raise InvalidMeasurement(f"no solution {selection!r}")
    return next(iter(candidates.values()))


def _survey_aliases(project, selection, active, entries):
    candidates = {}
    if RESULT_ID.fullmatch(selection):
        if result_path(project, selection).is_file():
            candidates[selection] = SurveySolution(selection, None)
        direct = load_registration(project, selection)
        if direct is not None and selection not in {entry.id for entry in entries}:
            identity = registration_identity(project, direct, selection)
            candidates[identity] = SurveySolution(identity, selection)
    names = solution_names(project)
    for entry in entries:
        identity = saved_solution_identity(project, entry)
        if identity and (identity == selection or entry.id == selection or names.get(entry.id) == selection):
            solution = solution_doc(project, entry.id, solutions=entries)
            identity = registration_identity(project, solution, entry.id)
            candidates[identity] = SurveySolution(identity, entry.id)
    if active is not None and selection == active:
        existing = candidates.get(active)
        if existing is None or existing.suffix is None:
            candidates[active] = SurveySolution(active, "")
    return candidates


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
