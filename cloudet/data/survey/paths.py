"""Project-relative locations of survey recipes and results."""

from pathlib import Path


SURVEY_RECIPE = Path("objects", "measure_recipe.json")
SURVEY_RESULTS = Path("objects", "measure_results")
FACE_RECIPE_EXPORT = "face_recipe"  # Kind of portable recipe addressed by the names of faces.
MEASURE_GEOMETRY_EXPORT = "measure"  # Kind of full geometry and measurements export.
