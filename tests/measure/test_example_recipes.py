"""Sample recipes under examples/recipes/ must load and pass schema checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from cloudet.data.survey.recipe_checks import check_recipe
from cloudet.measure.recipe_files import load_recipe

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "recipes"

_SAMPLE_FILES = (
    "tracker_planes.json",
    "face_baseline.json",
)


@pytest.mark.parametrize("name", _SAMPLE_FILES)
def test_recipe_validates(name: str):
    path = _EXAMPLES / name
    assert path.is_file(), f"missing sample recipe {path}"
    recipe = load_recipe(path)
    check_recipe(recipe)
    assert recipe["version"] == 2
    assert recipe["units"] == "mm"
    assert recipe["faces"]
