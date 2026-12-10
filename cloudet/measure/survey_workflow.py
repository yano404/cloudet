"""Calculate and publish a complete survey result for a project."""

from dataclasses import dataclass
from pathlib import Path

from cloudet.data.files import capture_reads, project_writer
from cloudet.measure.measure_records import save_measure_results
from cloudet.measure.measure_survey import SurveyMeasurement, measure_survey
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.reduction_session import load_recipe
from cloudet.measure.source_comparison import compare_survey
from cloudet.measure.survey_assembly import SurveyAssembly, build_survey


@dataclass(frozen=True)
class SurveyRun:
    """The measured geometry, source diagnostics and the path to their record."""

    measurement: SurveyMeasurement
    comparisons: list
    assembly: SurveyAssembly
    saved: Path


def _assembly_recipe(project, explicit):
    path = project / "objects" / "measure_recipe.json" if explicit is None else Path(explicit)
    return load_recipe(path) if explicit is not None or path.is_file() else None


def run_survey(project, *, solution="", recipe_path=None, required_face=None) -> SurveyRun:
    """Measure one adjustment and publish the result under the caller's editing rights."""
    root = Path(project).resolve(strict=True)
    if not root.is_dir():
        raise InvalidMeasurement(f"project directory does not exist: {root}")
    with project_writer(root), capture_reads() as reads:
        measured = measure_survey(root, solution=solution)
        comparisons = compare_survey(measured)
        if required_face is not None and not any(face.face_id == required_face for face, _ in comparisons):
            raise InvalidMeasurement(f"no face {required_face!r}")
        assembly = build_survey(measured, _assembly_recipe(root, recipe_path))
        saved = save_measure_results(root, measured, comparisons, assembly, reads)
    return SurveyRun(measured, comparisons, assembly, saved)
