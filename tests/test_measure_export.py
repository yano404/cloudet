"""Export recorded values with their uncertainty components and physical units."""

from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from cloudet.data import exports

from cloudet.cli import main
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.measure.centre_size_recipe import OppositeFaces, add_centre_sizes
from cloudet.measure.editable_recipe import add_operation, available_geometry, recipe_from_result
from cloudet.measure.measure_export import export_choices, export_measure, measure_requirements
from cloudet.measure.measure_records import load_active_survey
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
    add_operation(recipe, action="offset", name="raised", choices={"plane": planes["left"]},
                  values={"distance_mm": 2.0})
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
    assert not document["body"]["points"]
    assert saved.read_bytes() == before


def test_dimension_uncertainty_is_the_saved_combination(dimensions):
    project, saved, destination = dimensions
    export_measure(project, destination)
    recorded = json.loads(saved.read_text())["body"]["assembly"]["measurements"][0]
    exported, = json.loads(destination.read_text())["body"]["measures"]

    assert exported["value"] == recorded["value"]
    assert exported["uncertainty"]["combined"] == [recorded["uncertainty"]["combined"]["sigma"][0] * 1000]
    assert exported["requirement"] == {"scope": "one_scan", "status": "meets", "limit_um": 100.0}


def test_marking_a_point_excludes_unmarked_dimensions(dimensions):
    project, _, destination = dimensions
    export_measure(project, destination, chosen=("centre:housing:x:centre",))
    record = json.loads(destination.read_text())["body"]
    point, = record["points"].values()

    assert record["measures"] == []
    assert point["kind"] == "point"
    assert point["name"] == "Housing centre x"
    assert len(point["xyz"]) == 3


def test_plane_export_uses_microradians_for_largest_tilt(dimensions):
    project, saved, destination = dimensions
    name = "raised"
    export_measure(project, destination, chosen=(name,))
    plane, = json.loads(destination.read_text())["body"]["planes"].values()
    recorded = json.loads(saved.read_text())["body"]["assembly"]["planes"][name]
    covariance = np.asarray(recorded["uncertainty"]["combined"]["covariance"])
    tilt_rad = np.sqrt(np.linalg.eigvalsh(covariance[:3, :3])[-1])

    assert plane["uncertainty_units"] == ["µm", "µrad"]
    assert plane["uncertainty"]["combined"][1] == pytest.approx(tilt_rad * 1e6)


def test_export_does_not_overwrite_a_measurement_record(dimensions):
    project, saved, _ = dimensions
    before = saved.read_bytes()

    with pytest.raises(CalculationRefused, match="outside the project records"):
        export_measure(project, saved)

    assert saved.read_bytes() == before

def test_cli_export_protects_existing_reference_points(dimensions, capsys):
    from cloudet.data.references import References, RefPoint, World, save_references

    project, _, _ = dimensions
    target = save_references(project, References([RefPoint("datum", World((1., 2., 3.)))]))
    original = target.read_bytes()

    assert main(["measure", "export", str(project), str(target)]) == 1
    assert "outside the project records" in capsys.readouterr().err
    assert target.read_bytes() == original


def test_export_protects_an_existing_document_outside_the_project(dimensions):
    project, _, destination = dimensions
    original = b'{"note": "keep this"}\n'
    destination.write_bytes(original)

    with pytest.raises(CalculationRefused, match="not an existing .* export"):
        export_measure(project, destination)

    assert destination.read_bytes() == original


def test_an_export_can_replace_an_earlier_export(dimensions):
    project, _, destination = dimensions
    export_measure(project, destination)

    export_measure(project, destination, chosen=("centre:housing:x:centre",))

    assert list(json.loads(destination.read_bytes())["body"]["points"]) == ["centre:housing:x:centre"]


def test_geometry_summary_has_only_the_marked_dimensions(dimensions):
    project, _, destination = dimensions
    export_measure(project, destination, chosen=("centre:housing:x:size",))

    summary = json.loads(destination.with_name("dimensions_summary.json").read_bytes())["body"]
    assert [value["name"] for value in summary["measures"]] == ["Housing width x"]
    assert not summary["points"]


def test_a_failed_summary_leaves_the_export_pair_at_its_previous_version(dimensions, monkeypatch):
    project, _, destination = dimensions
    export_measure(project, destination)
    summary = destination.with_name("dimensions_summary.json")
    original = (destination.read_bytes(), summary.read_bytes())
    write = exports.write_json_atomic

    def fail_summary(path, body, **options):
        if path.name == summary.name:
            assert path.parent != summary.parent
            assert destination.read_bytes() == original[0]
            raise OSError("publication interrupted")
        return write(path, body, **options)

    with monkeypatch.context() as patch:
        patch.setattr(exports, "write_json_atomic", fail_summary)
        with pytest.raises(OSError, match="publication interrupted"):
            export_measure(project, destination, chosen=("raised",))

    assert (destination.read_bytes(), summary.read_bytes()) == original
    export_measure(project, destination, chosen=("raised",))
    geometry, compact = (json.loads(path.read_bytes())["body"] for path in (destination, summary))
    assert geometry["publication"] == compact["publication"]
    assert set(compact["planes"]) == {"raised"}


def test_replacing_the_second_export_restores_the_first_on_failure(dimensions, monkeypatch):
    project, _, destination = dimensions
    export_measure(project, destination)
    summary = destination.with_name("dimensions_summary.json")
    original = (destination.read_bytes(), summary.read_bytes())
    publish = exports.publish_generation

    def fail_second(staged):
        first, second = staged
        publish((first,))
        assert destination.read_bytes() != original[0]
        assert second[1] == summary
        raise OSError("cannot replace summary")

    monkeypatch.setattr(exports, "publish_generation", fail_second)
    with pytest.raises(OSError, match="cannot replace summary"):
        export_measure(project, destination, chosen=("raised",))

    assert (destination.read_bytes(), summary.read_bytes()) == original


@pytest.mark.parametrize(("source_scans", "scope", "limit"), [
    (("scan",), "one_scan", 100),
    (("scan", "other"), "across_scans", 200),
    (("scan", None), "scan_and_photogrammetry", 200),
    ((None,), "photogrammetry_only", None),
])
def test_the_distance_limit_depends_on_the_contributing_sources(dimensions, source_scans, scope, limit):
    project, _, _ = dimensions
    record = load_active_survey(project)
    body = deepcopy(record.body)
    for face in body["faces"].values():
        face["sources"] = [{"scan": scan} for scan in source_scans]
    record = replace(record, body=body)

    requirement, = measure_requirements(record, export_choices(record)).values()

    assert requirement["scope"] == scope
    assert requirement.get("limit_um") == limit
