"""Keep saved export marks consistent with the recorded measurements."""

import pytest

from cloudet.cli import main
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.formats import RECIPE, store_payload
from cloudet.data.records import conversion_backup_path, read_record, write_record
from cloudet.data.survey.export_preferences import export_preferences_path, read_export_preferences
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.measure import measure_records, survey_calculation
from cloudet.measure.export_selection import export_selection
from cloudet.measure.measure_records import load_active_survey, save_survey_export
from cloudet.measure.survey_workflow import run_survey
from cloudet.migrate.project_formats import migrate_project
from tests.support.survey_testbed import opposing_faces_project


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


def test_refusal_keeps_no_marks(first_export_recipe, monkeypatch):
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


def test_failed_write_restores_marks(first_export_recipe, monkeypatch):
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
def measured_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    opposing_faces_project(project)
    run_survey(project)
    return project


def _embed_saved_marks(project, path, marked):
    document = read_record(path, MEASURE_RESULTS)
    body = document["body"]
    body["assembly"]["recipe"]["export"] = marked
    write_record(path, MEASURE_RESULTS, body, root=project, inputs=document["inputs"])


@pytest.mark.parametrize("marked", [[], ["face:left"]])
def test_conversion_preserves_marks(measured_project, marked):
    project = measured_project
    migrate_project(project)
    run = run_survey(project)
    _embed_saved_marks(project, run.saved, marked)
    before = run.saved.read_bytes()
    preferences = export_preferences_path(project)

    with pytest.raises(CalculationRefused, match="cloudet migrate"):
        load_active_survey(project)
    assert not preferences.exists()
    with pytest.raises(CalculationRefused, match="cloudet migrate"):
        run_survey(project)
    assert str(preferences) in migrate_project(project, dry_run=True)
    assert not preferences.exists() and run.saved.read_bytes() == before

    assert main(["migrate", str(project)]) == 0

    assert read_export_preferences(project, run.measurement.solution.identity) is not None
    assert conversion_backup_path(run.saved, before).read_bytes() == before
    reopened = load_active_survey(project)
    assert "export" not in reopened.body["assembly"]["recipe"]
    assert export_selection(reopened) == tuple(marked)
    assert not migrate_project(project)


def test_conversion_keeps_explicit_marks(measured_project):
    project = measured_project
    migrate_project(project)
    run = run_survey(project)
    save_survey_export(project, load_active_survey(project), ("face:right",))
    _embed_saved_marks(project, run.saved, ["face:left"])
    preferences = export_preferences_path(project)
    before = preferences.read_bytes()

    assert main(["migrate", str(project)]) == 0

    assert preferences.read_bytes() == before
    assert export_selection(load_active_survey(project)) == ("face:right",)
