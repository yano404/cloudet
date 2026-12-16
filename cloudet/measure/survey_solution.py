"""Identify the adjustment used for a set of measurements."""

from dataclasses import dataclass

from cloudet.data.survey.paths import RESULT_ID, result_path
from cloudet.data.calculation_values import VALUE_VERSION, calculation_input_version
from cloudet.data.input_versions import INPUTS
from cloudet.data.photogrammetry import photogrammetry_path
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.registration_files import load_registration, registration_identity
from cloudet.data.solution_catalogue import saved_solution_identity, solution_doc, solution_names
from cloudet.data.solutions import load_solutions
from cloudet.data.survey.measurement_errors import InvalidMeasurement


@dataclass(frozen=True)
class SurveySolution:
    """The result identity and, when selected by adjustment, its file suffix."""

    identity: str
    suffix: str | None


def identify_adjustment(project, suffix, registration):
    """Identify the saved adjustment already read by the caller."""
    return SurveySolution(registration_identity(project, registration, suffix), suffix)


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
        identity = saved_solution_identity(entry)
        if identity and (identity == selection or entry.id == selection or names.get(entry.id) == selection):
            solution = solution_doc(project, entry.id, solutions=entries)
            identity = registration_identity(project, solution, entry.id)
            candidates[identity] = SurveySolution(identity, entry.id)
    if active is not None and selection == active:
        existing = candidates.get(active)
        if existing is None or existing.suffix is None:
            candidates[active] = SurveySolution(active, "")
    return candidates


def photogrammetry_frame_version(project, registration, reads):
    """Identify the adjustment's photo frame using the observations Measure read."""
    if (registration.get("reference") or {}).get("kind") != "photogrammetry":
        return None
    versions = registration.get("observation_versions")
    if not isinstance(versions, dict):
        return None
    photo = INPUTS["photogrammetry"]
    version = versions.get(photo)
    observed = calculation_input_version(project, photo, reads.get(photogrammetry_path(project).resolve()))
    if observed is not None and version == observed:
        return version
    return None


def recorded_photogrammetry_frame(record):
    """Verify a saved frame using the value and byte evidence in its Measure record."""
    version = record.body.get("photo_frame_version")
    if record.body["frame"] != "photogrammetry" or not isinstance(version, str) or not version.startswith(VALUE_VERSION):
        return None
    suffix = version.removeprefix(VALUE_VERSION)
    if len(suffix) != 64 or any(character not in "0123456789abcdef" for character in suffix):
        return None
    receipts = [entry for entry in record.inputs if entry["path"] == INPUTS["photogrammetry"]]
    if len({entry["digest"] for entry in receipts}) != 1:
        return None
    if any(not entry.get("present", True) or entry.get("values") != version or entry["digest"] == suffix
           for entry in receipts):
        return None
    return version
