"""Export recorded values with their uncertainty components and physical units."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from cloudet.cli import main
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data import exports
from cloudet.data.formats import RECIPE, TRANSFORMS, store_payload
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.survey.build_commands import geometry_command, result_command
from cloudet.data.survey.export_preferences import export_preferences_path
from cloudet.data.project_updates import capture_project_edit
from cloudet.data.references import RefPoint, References, World, save_references
from cloudet.data.registration_files import transforms_path
from cloudet.data.solution_catalogue import (
    keep_in_use,
    measure_solution,
    rename_solution,
    solution_doc,
)
from cloudet.data.survey.paths import SURVEY_RECIPE
from cloudet.measure import measure_records, survey_calculation, survey_workflow
from cloudet.data.survey.centre_size_recipe import OppositeFaces, add_centre_sizes
from cloudet.data.survey.editable_recipe import add_operation, available_geometry, recipe_from_result
from cloudet.measure.export_selection import displayed_assembly_rows, export_choices, export_selection
from cloudet.measure.measure_export import export_measure, measure_requirements
from cloudet.measure.measure_records import load_active_survey, save_survey_export
from cloudet.measure.survey_workflow import run_survey, save_survey_build, save_survey_recipe

from tests.support.project_records import write_project_record
from tests.support.survey_testbed import (
    fixed_adjustment,
    opposing_faces_project,
    opposing_scans_project,
)


@pytest.fixture
def first_export_recipe(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    opposing_faces_project(project)
    recipe = tmp_path / "selected.json"
    body = {"units": "mm", "faces": {"face:left": {"face_id": "left"}, "face:right": {"face_id": "right"}},
            "construct": [], "measures": [], "export": ["face:left"]}
    store_payload(recipe, RECIPE, body)
    return project, recipe, body


def test_refused_first_result_keeps_no_export_choices(first_export_recipe, monkeypatch):
    project, recipe, body = first_export_recipe
    build = survey_calculation.build_survey

    def change_recipe_after_build(*args, **kwargs):
        assembly = build(*args, **kwargs)
        store_payload(recipe, RECIPE, {**body, "export": ["face:right"]})
        return assembly

    with monkeypatch.context() as patch:
        patch.setattr(survey_calculation, "build_survey", change_recipe_after_build)
        with pytest.raises(ValueError, match="selected.json changed"):
            run_survey(project, recipe_path=recipe)

    assert not export_preferences_path(project).exists()
    assert load_active_survey(project) is None
    run_survey(project, recipe_path=recipe)
    assert export_selection(load_active_survey(project)) == ("face:right",)


def test_interrupted_first_result_rolls_back_export_choices(first_export_recipe, monkeypatch):
    project, recipe, _ = first_export_recipe

    def interrupt_result(*_args, **_kwargs):
        assert export_preferences_path(project).is_file()
        raise OSError("cannot publish measured result")

    with monkeypatch.context() as patch:
        patch.setattr(measure_records, "write_record", interrupt_result)
        with pytest.raises(OSError, match="cannot publish measured result"):
            run_survey(project, recipe_path=recipe)

    assert not export_preferences_path(project).exists()
    assert load_active_survey(project) is None


@pytest.fixture
def fitted_planes(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    opposing_faces_project(project)
    run_survey(project)
    return project, tmp_path / "dimensions.json"


@pytest.fixture
def dimensions(fitted_planes):
    project, destination = fitted_planes
    record = load_active_survey(project)
    planes = {choice.identity: choice for choice in available_geometry(record, {})}
    pairs = (OppositeFaces("x", planes["left"], planes["right"]), OppositeFaces("y", None, None), OppositeFaces("z", None, None))
    recipe = add_centre_sizes(recipe_from_result(record), "housing", "Housing", pairs)
    add_operation(recipe, action="offset", name="raised", choices={"plane": planes["left"]},
                  values={"distance_mm": 2.0})
    recipe.pop("export", None)
    save_survey_recipe(project, record, recipe)
    run = run_survey(project)
    return project, run.saved, destination


def test_missing_marks_cover_visible_rows(dimensions):
    """Read a result without marks without rewriting it."""
    project, saved, destination = dimensions
    before = saved.read_bytes()
    assert main(["measure", "export", str(project), str(destination)]) == 0
    document = json.loads(destination.read_text())

    assert document["format"] == "cloudet.export.measure"
    assert document["inputs"] == []
    assert document["body"]["points"]
    assert "raised" in document["body"]["planes"]
    assert any("face_id" in plane for plane in document["body"]["planes"].values())
    assert saved.read_bytes() == before


def test_empty_marks_refuse_output(dimensions):
    project, _, destination = dimensions
    save_survey_export(project, load_active_survey(project), ())

    with pytest.raises(CalculationRefused, match="Mark at least one"):
        export_measure(project, destination)

    assert not destination.exists()


def test_recalculation_keeps_marks(dimensions):
    project, _, _ = dimensions
    save_survey_export(project, load_active_survey(project), ("raised",))

    run_survey(project)

    assert export_selection(load_active_survey(project)) == ("raised",)


def test_cli_cannot_include_an_unmarked_row(dimensions, capsys):
    project, _, destination = dimensions
    save_survey_export(project, load_active_survey(project), ())
    command = ["measure", "export", str(project), str(destination), "--item", "raised"]

    assert main(command) == 1
    assert "Mark these quantities before exporting" in capsys.readouterr().err
    assert not destination.exists()


def test_marked_helper_remains_visible(dimensions):
    project, _, _ = dimensions
    helper = "centre:housing:x:far"
    record = save_survey_export(project, load_active_survey(project), (helper,))

    assert helper in {row.identity for row in displayed_assembly_rows(record)}


def test_refitting_an_import_keeps_marks(dimensions):
    project, _, _ = dimensions
    recipe = recipe_from_result(load_active_survey(project))
    recipe["export"] = ["raised"]
    path = project / "alternate_recipe.json"
    store_payload(path, RECIPE, recipe)
    run_survey(project, recipe_path=path)
    save_survey_export(project, load_active_survey(project), ("face:left",))

    run_survey(project, recipe_path=path)

    assert export_selection(load_active_survey(project)) == ("face:left",)


def test_undo_of_rename_keeps_marks(dimensions):
    project, _, destination = dimensions
    record = save_survey_export(project, load_active_survey(project), ("face:left",))
    rename = geometry_command(recipe_from_result(record), "raised", name="Renamed")
    with capture_project_edit(project) as edit:
        save_survey_build(project, record, rename)

    edit.restore_records(undo=True)
    export_measure(project, destination)

    assert set(json.loads(destination.read_text())["body"]["planes"]) == {"face:left"}


def test_choices_leave_calculation_bytes(dimensions):
    project, saved, _ = dimensions
    history = operation_history_path(project)
    before = saved.read_bytes(), history.read_bytes()

    save_survey_export(project, load_active_survey(project), ())

    assert (saved.read_bytes(), history.read_bytes()) == before


def test_empty_checks_survive_open(dimensions):
    project, saved, _ = dimensions
    raw = json.loads(saved.read_text())
    raw["body"]["assembly"]["recipe"]["export"] = []
    saved.write_text(json.dumps(raw))

    assert export_selection(load_active_survey(project)) == ()
    assert not export_preferences_path(project).exists()


def test_refit_remembers_saved_checks(dimensions):
    project, saved, _ = dimensions
    raw = json.loads(saved.read_text())
    raw["body"]["assembly"]["recipe"]["export"] = ["face:left"]
    saved.write_text(json.dumps(raw))

    run_survey(project)

    assert export_selection(load_active_survey(project)) == ("face:left",)


def test_loading_recipe_excludes_checks(dimensions):
    project, _, _ = dimensions
    record = load_active_survey(project)
    recipe = recipe_from_result(record)
    recipe["export"] = []

    save_survey_recipe(project, record, recipe)

    assert "export" not in read_operation_history(project).operations[-1].values["recipe"]


def test_undo_of_delete_keeps_unchecked(dimensions):
    project, _, _ = dimensions
    record = save_survey_export(project, load_active_survey(project), ("face:left",))
    command = geometry_command(recipe_from_result(record), "raised")
    with capture_project_edit(project) as edit:
        save_survey_build(project, record, command)

    edit.restore_records(undo=True)
    restored = load_active_survey(project)

    assert "raised" in {row.identity for row in displayed_assembly_rows(restored)}
    assert export_selection(restored) == ("face:left",)


def test_reusing_name_defaults_to_checked(dimensions):
    project, _, _ = dimensions
    record = save_survey_export(project, load_active_survey(project), ("face:left",))
    save_survey_build(project, record, geometry_command(recipe_from_result(record), "raised"))
    current = load_active_survey(project)
    left = next(choice for choice in available_geometry(current, {}) if choice.identity == "left")
    command = result_command("offset", "raised", {"plane": left}, {"distance_mm": 3})

    save_survey_build(project, current, command)

    assert export_selection(load_active_survey(project)) == ("face:left", "raised")


def test_saved_combination_matches_sigma(dimensions):
    """Dimension uncertainty is the saved combination."""
    project, saved, destination = dimensions
    export_measure(project, destination)
    recorded = json.loads(saved.read_text())["body"]["assembly"]["measurements"][0]
    exported, = json.loads(destination.read_text())["body"]["measures"]

    assert exported["value"] == recorded["value"]
    assert exported["uncertainty"]["combined"] == [recorded["uncertainty"]["combined"]["sigma"][0] * 1000]
    assert exported["requirement"] == {"scope": "one_scan", "status": "meets", "limit_um": 100.0}


def test_point_export_skips_unmarked_dims(dimensions):
    """Marking a point excludes unmarked dimensions."""
    project, _, destination = dimensions
    export_measure(project, destination, chosen=("centre:housing:x:centre",))
    record = json.loads(destination.read_text())["body"]
    point, = record["points"].values()

    assert record["measures"] == []
    assert point["kind"] == "point"
    assert point["name"] == "Housing centre x"
    assert len(point["xyz"]) == 3


def test_unbound_plane_keeps_fitted_geometry(fitted_planes):
    project, destination = fitted_planes
    record = load_active_survey(project)
    fitted = record.body["faces"]["left"]
    choice = next(row for row in export_choices(record) if row.face_id == "left")

    export_measure(project, destination, chosen=(choice.identity,))

    plane, = json.loads(destination.read_text())["body"]["planes"].values()
    assert (plane["face_id"], plane["normal"], plane["d"], plane["uncertainty_origin_xyz_mm"]) == (
        "left", fitted["plane"][:3], fitted["plane"][3], fitted["anchor_xyz_mm"],
    )


def test_mixed_selection_reaches_both_files(dimensions):
    project, _, destination = dimensions
    face = next(row for row in export_choices(load_active_survey(project)) if row.face_id == "left")
    chosen = (face.identity, "raised", "centre:housing:x:size")

    export_measure(project, destination, chosen=chosen)

    for path in (destination, destination.with_name("dimensions_summary.json")):
        body = json.loads(path.read_text())["body"]
        assert set(body["planes"]) == {face.identity, "raised"}
        assert [measure["name"] for measure in body["measures"]] == ["Housing width x"]
        assert not body["lines"] and not body["points"]


def test_empty_selection_produces_no_files(dimensions):
    project, _, destination = dimensions
    with pytest.raises(CalculationRefused, match="Mark at least one"):
        export_measure(project, destination, chosen=())
    assert not destination.exists()


def test_plane_tilt_uses_microradians(dimensions):
    """Plane export uses microradians for largest tilt."""
    project, saved, destination = dimensions
    name = "raised"
    export_measure(project, destination, chosen=(name,))
    plane, = json.loads(destination.read_text())["body"]["planes"].values()
    recorded = json.loads(saved.read_text())["body"]["assembly"]["planes"][name]
    covariance = np.asarray(recorded["uncertainty"]["combined"]["covariance"])
    tilt_rad = np.sqrt(np.linalg.eigvalsh(covariance[:3, :3])[-1])

    assert plane["uncertainty_units"] == ["µm", "µrad"]
    assert plane["uncertainty"]["combined"][1] == pytest.approx(tilt_rad * 1e6)


def test_protects_saved_measurements(dimensions):
    """Export does not overwrite a measurement record."""
    project, saved, _ = dimensions
    before = saved.read_bytes()

    with pytest.raises(CalculationRefused, match="outside the project records"):
        export_measure(project, saved)

    assert saved.read_bytes() == before

def test_cli_protects_reference_points(dimensions, capsys):
    """Cli export protects existing reference points."""

    project, _, _ = dimensions
    target = save_references(project, References([RefPoint("datum", World((1., 2., 3.)))]))
    original = target.read_bytes()

    assert main(["measure", "export", str(project), str(target)]) == 1
    assert "outside the project records" in capsys.readouterr().err
    assert target.read_bytes() == original


def test_protects_existing_external_document(dimensions):
    """Export protects an existing document outside the project."""
    project, _, destination = dimensions
    original = b'{"note": "keep this"}\n'
    destination.write_bytes(original)

    with pytest.raises(CalculationRefused, match="not an existing .* export"):
        export_measure(project, destination)

    assert destination.read_bytes() == original


def test_can_replace_own_export(dimensions):
    """An export can replace an earlier export."""
    project, _, destination = dimensions
    export_measure(project, destination)

    export_measure(project, destination, chosen=("centre:housing:x:centre",))

    assert list(json.loads(destination.read_bytes())["body"]["points"]) == ["centre:housing:x:centre"]


def test_summary_lists_marked_dimensions(dimensions):
    """Geometry summary has only the marked dimensions."""
    project, _, destination = dimensions
    export_measure(project, destination, chosen=("centre:housing:x:size",))

    summary = json.loads(destination.with_name("dimensions_summary.json").read_bytes())["body"]
    assert [value["name"] for value in summary["measures"]] == ["Housing width x"]
    assert not summary["points"]


def test_failed_summary_keeps_export_pair(dimensions, monkeypatch):
    """A failed summary leaves the export pair at its previous version."""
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


def test_failed_pair_replacement_rolls_back(dimensions, monkeypatch):
    """Replacing the second export restores the first on failure."""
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
def test_distance_limit_follows_sources(dimensions, source_scans, scope, limit):
    """The distance limit depends on the contributing sources."""
    project, _, _ = dimensions
    record = load_active_survey(project)
    body = deepcopy(record.body)
    for face in body["faces"].values():
        source = face["sources"][0]
        face["sources"] = [{**source, "scan": scan} for scan in source_scans]
    record = replace(record, body=body)

    requirement, = measure_requirements(record, export_choices(record)).values()

    assert requirement["scope"] == scope
    assert requirement.get("limit_um") == limit


def test_explicit_id_checks_inputs(dimensions, capsys):
    project, saved, destination = dimensions
    objects = load_objects(project)
    objects.face("left").sources = []
    save_objects(project, objects)
    assert main(["measure", "export", str(project), str(destination), "--solution", saved.stem]) == 1
    assert "measured inputs changed" in capsys.readouterr().err
    assert not destination.exists()


@pytest.mark.parametrize("operation", ["build", "export"])
def test_ambiguous_selector_is_refused(dimensions, capsys, operation):
    project, _, destination = dimensions
    opposing_scans_project(project)
    run_survey(project, solution="s0001")
    run_survey(project, solution="s0002")
    rename_solution(project, "s0002", "first")
    arguments = ["measure", operation, str(project)]
    if operation == "export":
        arguments.append(str(destination))
    assert main([*arguments, "--solution", "first"]) == 1
    assert "Ambiguous solution 'first'" in capsys.readouterr().err


def test_old_poses_stay_separate(dimensions):
    project, _, _ = dimensions
    path = transforms_path(project)
    path.parent.mkdir(exist_ok=True)
    for shift in (1., 2.):
        placement = np.eye(4)
        placement[0, 3] = shift
        write_project_record(path, TRANSFORMS, {"version": 1, "units": "mm", "transforms": {"scan": placement.tolist()},
                                    "scans": {"scan": {"fixed": True}}})
        assert measure_solution(project) == ""
        entry = keep_in_use(project)
        assert measure_solution(project) == entry.id
        assert solution_doc(project, entry.id)["transforms"]["scan"][0][3] == shift


def test_kept_results_ignore_active_switch(dimensions):
    project, _, destination = dimensions
    opposing_scans_project(project)
    fixed_adjustment(project, "active", translations={"scan": (0, 0, 0), "other": (0, 0, 0)})
    run = run_survey(project, solution="s0001")
    assert "registration/transforms.json" not in {entry["path"] for entry in run.reads.measurement_inputs()}
    fixed_adjustment(project, "next", translations={"scan": (0, 0, 0), "other": (2, 0, 0)})
    rename_solution(project, "s0001", "Renamed")
    export_measure(project, destination, solution="Renamed")
    exported = json.loads(destination.read_text())["body"]
    assert exported["solution"]["adjustment_id"] == "first"


def test_recipe_survives_failed_publication(dimensions, monkeypatch):
    project, result, _ = dimensions
    active = load_active_survey(project)
    destination = project / SURVEY_RECIPE
    original = destination.read_bytes(), result.read_bytes()
    recipe = recipe_from_result(active)
    recipe["construct"] = [step for step in recipe["construct"] if step["id"] != "raised"]

    def fail(*_args, **_kwargs):
        raise OSError("publication interrupted")

    monkeypatch.setattr(survey_workflow, "save_measure_results", fail)
    with pytest.raises(OSError, match="publication interrupted"):
        save_survey_recipe(project, active, recipe)
    assert (destination.read_bytes(), result.read_bytes()) == original
    assert load_active_survey(project).is_current
