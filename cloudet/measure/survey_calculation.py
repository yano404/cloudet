"""Measure, compare and assemble a survey without publishing its results."""

from dataclasses import dataclass, replace

from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.measure.face_inputs import FitCatalogue
from cloudet.measure.history.placements import TimelinePointInputs
from cloudet.measure.measure_survey import SurveyMeasurement, measure_survey
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.recipe_checks import CheckedRecipe
from cloudet.measure.source_comparison import compare_survey
from cloudet.measure.survey_assembly import SurveyAssembly, build_survey
from cloudet.measure.survey_solution import SurveySolution


@dataclass(frozen=True)
class SurveyPlan:
    """The adjustment, geometry and recipe to use in one calculation."""

    solution: str | SurveySolution = ACTIVE_SOLUTION
    catalogue: FitCatalogue | None = None
    recipe: dict | None = None
    required_face: str | None = None
    build_notices: tuple[str, ...] = ()
    checked_recipe: CheckedRecipe | None = None
    point_inputs: TimelinePointInputs | None = None


@dataclass(frozen=True)
class SurveyCalculation:
    """The measured faces, source comparisons and assembly."""

    measurement: SurveyMeasurement
    comparisons: list
    assembly: SurveyAssembly


def calculate_survey(root, plan: SurveyPlan, *, cancelled=None, progress=None) -> SurveyCalculation | None:
    """Fit the selected faces, compare their sources and build the requested assembly."""
    measured = measure_survey(root, solution=plan.solution, catalogue=plan.catalogue,
                              cancelled=cancelled, progress=progress, point_inputs=plan.point_inputs)
    if measured is None or (cancelled is not None and cancelled()):
        return None
    comparisons = compare_survey(measured)
    if plan.required_face is not None and not any(face.face_id == plan.required_face for face, _ in comparisons):
        raise InvalidMeasurement(f"no face {plan.required_face!r}")
    assembly = build_survey(measured, plan.recipe)
    if plan.checked_recipe is not None:
        _require_built_quantities(plan.checked_recipe, assembly)
    if plan.build_notices:
        assembly = replace(assembly, warnings=(*assembly.warnings, *plan.build_notices))
    return SurveyCalculation(measured, comparisons, assembly)


def _require_built_quantities(checked, assembly):
    expected = {step.recorded["id"] for step in checked.constructions}
    expected.update(step["id"] for step in checked.measurements)
    actual = set(assembly.planes) | set(assembly.lines) | set(assembly.points)
    actual.update(row["id"] for row in assembly.measurements)
    missing = sorted(expected - actual)
    if checked.frame is not None and assembly.frame is None:
        missing.append("the selected coordinate frame")
    if missing:
        detail = "; ".join(assembly.warnings)
        raise InvalidMeasurement(f"Could not build {', '.join(missing)}." + (f" {detail}" if detail else ""))
