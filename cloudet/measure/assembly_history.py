"""Compare quantities recorded under separate adjustments."""

from dataclasses import dataclass
from pathlib import Path

from cloudet.data.survey.paths import SURVEY_RESULTS
from cloudet.data.files import project_reader
from cloudet.data.osfiles import glob_files
from cloudet.data.solutions import load_solutions
from cloudet.core.constants import MICROMETRES_PER_MILLIMETRE, MICRORADIANS_PER_DEGREE
from cloudet.measure.assembly_rows import assembly_rows
from cloudet.measure.survey_solution import RESULT_ID
from cloudet.measure.measure_records import (
    incompatible_assemblies, read_recorded_survey, same_photogrammetry_frame,
)
from cloudet.data.solution_catalogue import solution_label, solution_names


@dataclass(frozen=True)
class SavedAssembly:
    """A saved result identity and the name shown when it was measured."""

    identity: str
    label: str


@dataclass(frozen=True)
class AssemblyDelta:
    """A quantity before and after an adjustment switch, with a supported difference."""

    name: str
    before: tuple
    after: tuple
    unit: str
    difference: tuple
    difference_unit: str
    unavailable: str = ""
    current_uncertainty: tuple = ()
    uncertainty_units: tuple = ()


@dataclass(frozen=True)
class AssemblyComparison:
    """Rows for the two named measurements and any reason to withhold subtraction."""

    before: SavedAssembly
    after: SavedAssembly
    rows: tuple[AssemblyDelta, ...]
    notice: str


def assembly_names(project):
    """Resolve friendly names by stable adjustment IDs."""
    labels = solution_names(project)
    return {solution.extra["adjustment_id"]: solution_label(solution.id, labels) for solution in load_solutions(project)
            if solution.extra.get("adjustment_id") is not None}


def saved_assemblies(project):
    """List results that can be selected without reading all their geometries."""
    with project_reader(project):
        names = assembly_names(project)
        directory = Path(project) / SURVEY_RESULTS
        if not directory.is_dir():
            return ()
        records = [SavedAssembly(path.stem, names.get(path.stem, path.stem))
                   for path in glob_files(directory, "*.json") if RESULT_ID.fullmatch(path.stem)]
        return tuple(sorted(records, key=lambda result: (result.label.casefold(), result.identity)))


def _row_delta(left, right, reason, *, shared_frame):
    row = right or left
    length = row.unit == "mm"
    scale = MICROMETRES_PER_MILLIMETRE if length else MICRORADIANS_PER_DEGREE
    old, new = left.values if left is not None else (), right.values if right is not None else ()
    if not reason:
        if not old or not new or len(old) != len(new) or left.kind != right.kind:
            reason = "This quantity was not computed in both solutions."
        elif not row.measurement and not shared_frame:
            reason = "Absolute positions need a verified shared photogrammetry frame."
    difference = () if reason else tuple((after - before) * scale for before, after in zip(old, new))
    uncertainty = right.uncertainty.get("combined", ()) if right is not None else ()
    return AssemblyDelta(
        row.name, old, new, row.unit, difference, "µm" if length else "µrad", reason,
        uncertainty or (), right.sigma_units if right is not None else (),
    )


def compare_assembly(project, previous, current, current_name):
    """Compare the saved assembly with the active values, retaining both results."""
    with project_reader(project):
        earlier = read_recorded_survey(project, previous.identity)
    left = {row.identity: row for row in assembly_rows(earlier)}
    right = {row.identity: row for row in assembly_rows(current)}
    reason = incompatible_assemblies(earlier.body, current.body)
    same_photo_frame = same_photogrammetry_frame(earlier.body, current.body)
    rows = tuple(_row_delta(left.get(key), right.get(key), reason, shared_frame=same_photo_frame)
                 for key in dict.fromkeys((*right, *left)))
    current_result = SavedAssembly(current.solution.identity, current_name)
    note = reason or "Uncertainty of Δ is unavailable because the cross-solution covariance was not recorded."
    return AssemblyComparison(previous, current_result, rows, note)
