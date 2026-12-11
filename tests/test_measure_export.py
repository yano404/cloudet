"""Export recorded values with their uncertainty components and physical units."""

import json

import pytest

from cloudet.cli import main
from cloudet.measure.centre_size_recipe import OppositeFaces, add_centre_sizes
from cloudet.measure.editable_recipe import available_geometry, recipe_from_result
from cloudet.measure.measure_export import export_measure
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.survey_workflow import run_survey, save_survey_recipe
from survey_testbed import opposing_faces_project


@pytest.fixture
def dimensions(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    opposing_faces_project(project)
    run_survey(project)
    record = load_active_survey(project)
    planes = {choice.identity: choice for choice in available_geometry(record, {})}
    pairs = (OppositeFaces("x", planes["left"], planes["right"]), OppositeFaces("y", None, None), OppositeFaces("z", None, None))
    recipe = add_centre_sizes(recipe_from_result(record), "housing", "Housing", pairs)
    save_survey_recipe(project, record, recipe)
    run = run_survey(project)
    return project, run.saved, tmp_path / "dimensions.json"


def test_default_writes_only_the_dimensions(dimensions):
    project, saved, destination = dimensions
    before = saved.read_bytes()
    assert main(["measure", "export", str(project), str(destination)]) == 0
    document = json.loads(destination.read_text())

    assert document["format"] == "cloudet.export.measure"
    assert document["inputs"] == []
    assert document["body"]["constructions"] == []
    assert saved.read_bytes() == before


def test_dimension_uncertainty_is_the_saved_combination(dimensions):
    project, saved, destination = dimensions
    export_measure(project, destination)
    recorded = json.loads(saved.read_text())["body"]["assembly"]["measurements"][0]
    exported, = json.loads(destination.read_text())["body"]["measurements"]

    assert exported["value"] == recorded["value"]
    assert exported["uncertainty"]["combined"] == [recorded["uncertainty"]["combined"]["sigma"][0] * 1000]
    assert exported["requirement"] == {"scope": "one_scan", "status": "meets", "limit_um": 100.0}


def test_marking_a_point_excludes_unmarked_dimensions(dimensions):
    project, _, destination = dimensions
    export_measure(project, destination, chosen=("centre:housing:x:centre",))
    record = json.loads(destination.read_text())["body"]
    point, = record["constructions"]

    assert record["measurements"] == []
    assert point["kind"] == "point"
    assert point["name"] == "Housing centre x"
    assert len(point["xyz_mm"]) == 3


def test_export_does_not_overwrite_a_measurement_record(dimensions):
    project, saved, _ = dimensions
    before = saved.read_bytes()

    with pytest.raises(InvalidMeasurement, match="outside the records used"):
        export_measure(project, saved)

    assert saved.read_bytes() == before
