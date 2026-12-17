"""Sample recipes under examples/recipes/ must load and pass schema checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from cloudet.data.exports import export_record_format
from cloudet.data.formats import RECIPE, load_payload, store_payload
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import save_objects
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_records import object_catalogue_payload
from cloudet.data.operations.operation_history import (
    PROJECT_INPUT, PROJECT_SEED, OperationHistory, operation_history_path,
)
from tests.support.project_records import save_operation_history
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.records import write_record
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.paths import FACE_RECIPE_EXPORT, SURVEY_RECIPE
from cloudet.data.survey.recipe_checks import check_recipe
from cloudet.data.survey.recipe_operations import unavailable_recipe_edits
from cloudet.measure.recipe_files import load_recipe, replay_project_recipe
from cloudet.surfaces.catalogue_edits import edit_objects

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


@pytest.mark.parametrize("version", [2.0, 2.9, "3", True])
@pytest.mark.parametrize("portable", [False, True])
def test_first_catalogue_edit_preserves_invalid_recipe(tmp_path, version, portable):
    payload = {"version": version, "faces": {}}
    kind = export_record_format(FACE_RECIPE_EXPORT) if portable else RECIPE
    if not portable:
        payload["recipe_version"] = payload.pop("version")
    recipe = write_record(tmp_path / SURVEY_RECIPE, kind, payload, root=tmp_path)
    catalogue = save_objects(tmp_path, Objects(unassigned=[Face("base", "Base")]))
    original = (recipe.read_bytes(), catalogue.read_bytes())

    with pytest.raises(ValueError, match="recipe version must be an integer"):
        edit_objects(tmp_path, "rename face", "base", "Boundary", workspace="measure")

    assert not operation_history_path(tmp_path).exists()
    assert (recipe.read_bytes(), catalogue.read_bytes()) == original


@pytest.mark.parametrize("version", [2, 3])
def test_first_catalogue_edit_seeds_integer_recipe(tmp_path, version):
    store_payload(tmp_path / SURVEY_RECIPE, RECIPE, _recipe(version), root=tmp_path)
    save_objects(tmp_path, Objects(unassigned=[Face("base", "Base")]))

    edit_objects(tmp_path, "rename face", "base", "Boundary", workspace="measure")
    history, replayed = replay_project_recipe(tmp_path)

    assert history.operations[0].values["recipe"]["version"] == version
    assert replayed.state["version"] == version


@pytest.mark.parametrize("kind", [PROJECT_SEED, PROJECT_INPUT, "measure.recipe.load"])
@pytest.mark.parametrize("version", [2.9, "3", True])
def test_replay_reports_invalid_recipe_versions_without_rewriting_history(tmp_path, kind, version):
    objects = Objects(unassigned=[Face("base", "Base")])
    save_objects(tmp_path, objects)
    catalogue = object_catalogue_payload(objects)
    valid = {"units": "mm", "faces": {"base": {"face_id": "base"}}}
    initial = record_operation(PROJECT_SEED, values={"recipe": valid, "catalogue": catalogue})
    values = {"recipe": {"version": version, "faces": {}}}
    if kind == PROJECT_SEED:
        values["catalogue"] = catalogue
    invalid = record_operation(kind, values=values)
    operations = (invalid,) if kind == PROJECT_SEED else (initial, invalid)
    path = save_operation_history(tmp_path, OperationHistory(operations), expected_version=None)
    original = path.read_bytes()

    history, replayed = replay_project_recipe(tmp_path)

    assert replayed.state == ({} if kind == PROJECT_SEED else valid)
    assert replayed.outcomes[-1].status is OperationStatus.UNAVAILABLE
    assert "recipe version must be an integer" in replayed.outcomes[-1].reason
    assert any("recipe version must be an integer" in notice for notice in unavailable_recipe_edits(history, replayed))
    assert path.read_bytes() == original



@pytest.mark.parametrize(("older", "reason"), [
    ({"recipe_version": 1}, "unsupported recipe version 1"),
    ({}, "saved recipe has no recipe_version"),
    ({"recipe_version": 2, "faces": {"base": {"face_id": "base", "delta_mm": 1.0}}},
     "unsupported face field"),
    ({"recipe_version": 3, "construct": [{"op": "offset", "of": "base"}]},
     "unsupported construct operands"),
])
def test_common_recipe_reader_refuses_retired_content(tmp_path, older, reason):
    path = write_record(tmp_path / "recipe.json", RECIPE, older, root=tmp_path)
    before = path.read_bytes()

    with pytest.raises(ValueError, match=reason):
        load_payload(path, RECIPE)

    assert path.read_bytes() == before


def test_recipe_writer_refuses_version_one(tmp_path):
    path = store_payload(tmp_path / "recipe.json", RECIPE, _recipe(2), root=tmp_path)
    before = path.read_bytes()

    with pytest.raises(ValueError, match="unsupported recipe version 1"):
        store_payload(path, RECIPE, _recipe(1), root=tmp_path)

    assert path.read_bytes() == before
