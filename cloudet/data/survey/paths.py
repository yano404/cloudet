"""Project-relative locations of survey recipes and results."""

from pathlib import Path
import re

from cloudet.core.calculation_errors import CalculationRefused


SURVEY_RECIPE = Path("objects", "measure_recipe.json")
SURVEY_RESULTS = Path("objects", "measure_results")
FACE_RECIPE_EXPORT = "face_recipe"  # Kind of portable recipe addressed by the names of faces.
MEASURE_GEOMETRY_EXPORT = "measure"  # Kind of full geometry and measurements export.


RESULT_ID = re.compile(r"[A-Za-z0-9_-]+")


def result_path(project, identity):
    """Locate the measured result named by one adjustment identity."""
    if not isinstance(identity, str) or RESULT_ID.fullmatch(identity) is None:
        raise CalculationRefused(f"invalid solution ID {identity!r}")
    return Path(project) / SURVEY_RESULTS / f"{identity}.json"
