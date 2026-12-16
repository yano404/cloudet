"""Sample recipes under examples/recipes/ must load and pass schema checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from cloudet.data.exports import export_record_format
from cloudet.data.formats import RECIPE, store_payload
from cloudet.data.records import write_record
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.paths import FACE_RECIPE_EXPORT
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


def _recipe(version):
    return {"version": version, "units": "mm", "faces": {"base": {"face_id": "base"}}}


@pytest.mark.parametrize("version", [2.0, 3.0, 2.9, 3.9, "3", True])
@pytest.mark.parametrize("portable", [False, True])
def test_recipe_file_rejects_nonintegers(tmp_path, version, portable):
    payload = _recipe(version)
    kind = export_record_format(FACE_RECIPE_EXPORT) if portable else RECIPE
    if not portable:
        payload["recipe_version"] = payload.pop("version")
        payload.pop("units")
    path = write_record(tmp_path / "recipe.json", kind, payload, root=tmp_path)

    with pytest.raises(ValueError, match="recipe version must be an integer"):
        load_recipe(path)


@pytest.mark.parametrize("version", [2.0, 3.9, "3", True])
def test_recipe_execution_rejects_nonints(version):
    recipe = _recipe(version)

    with pytest.raises(InvalidMeasurement, match="recipe version must be an integer"):
        check_recipe(recipe)

    assert recipe == _recipe(version)


@pytest.mark.parametrize("version", [2.0, True])
def test_bad_version_keeps_saved_recipe(tmp_path, version):
    path = store_payload(tmp_path / "recipe.json", RECIPE, _recipe(3), root=tmp_path)
    before = path.read_bytes()

    with pytest.raises(ValueError, match="recipe version must be an integer"):
        store_payload(path, RECIPE, _recipe(version), root=tmp_path)

    assert path.read_bytes() == before


@pytest.mark.parametrize("version", [2, 3])
def test_integer_version_is_preserved(tmp_path, version):
    recipe = _recipe(version)
    project = store_payload(tmp_path / "recipe.json", RECIPE, recipe, root=tmp_path)
    portable = write_record(tmp_path / "portable.json", export_record_format(FACE_RECIPE_EXPORT), recipe, root=tmp_path)

    for path in (project, portable):
        loaded = load_recipe(path)
        check_recipe(loaded)
        assert loaded == recipe
        assert type(loaded["version"]) is int
