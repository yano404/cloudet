"""Keep saved export marks consistent with the recorded measurements."""

import pytest

from cloudet.data.formats import RECIPE, store_payload
from cloudet.data.survey.export_preferences import export_preferences_path
from cloudet.measure import measure_records, survey_calculation
from cloudet.measure.export_selection import export_selection
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey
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
