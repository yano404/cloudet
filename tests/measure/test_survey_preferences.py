"""Keep saved export marks consistent with the recorded measurements."""

import pytest

from cloudet.data.files import PROJECT_UPDATE_DIR, track_publications
from cloudet.data.formats import RECIPE, store_payload
from cloudet.data.operations.operation_history import operation_history_path
from cloudet.data.project_updates import capture_project_edit
from cloudet.data.survey.export_preferences import export_preferences_path
from cloudet.data.survey.paths import result_path
from cloudet.measure import measure_records, survey_calculation
from cloudet.measure.export_selection import export_selection
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_reads import SurveyReadSet
from cloudet.measure.survey_workflow import run_survey, save_survey_recipe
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


@pytest.fixture
def checked_outputs(monkeypatch):
    checks = 0
    outputs = []
    require_current = SurveyReadSet.require_current

    def verify(reads):
        nonlocal checks
        checks += 1
        require_current(reads)

    def observe(handler):
        def observe_one(staged, target):
            before = checks
            handler(staged, target)
            outputs.extend([target] * (checks - before))

        return track_publications(observe_one)

    monkeypatch.setattr(SurveyReadSet, "require_current", verify)
    monkeypatch.setattr(measure_records, "track_publications", observe)
    return outputs


@pytest.mark.parametrize("initial_settings", [False, True], ids=["result-only", "with-settings"])
def test_survey_checks_each_written_output_once(first_export_recipe, checked_outputs, initial_settings):
    project, recipe, _ = first_export_recipe
    recipe_path = recipe if initial_settings else None

    first = run_survey(project, recipe_path=recipe_path)
    expected = [export_preferences_path(project), first.saved] if initial_settings else [first.saved]
    assert checked_outputs == expected
    previous = load_active_survey(project).body

    checked_outputs.clear()
    second = run_survey(project, recipe_path=recipe_path)
    assert second.saved == first.saved
    assert load_active_survey(project).body == previous
    assert checked_outputs == [second.saved]


def test_build_checks_only_the_result_inside_a_history_edit(first_export_recipe, checked_outputs):
    project, _, recipe = first_export_recipe
    measured = run_survey(project).saved
    previous = measured.read_bytes()
    checked_outputs.clear()

    with capture_project_edit(project) as edit:
        path = save_survey_recipe(project, load_active_survey(project), recipe)

    history_path = operation_history_path(project)
    outputs = (path, history_path, measured)
    assert set(edit.changed_paths) == set(outputs)
    assert checked_outputs == [measured]
    saved = tuple(output.read_bytes() for output in outputs)
    edit.restore_records(undo=True)
    assert not path.exists() and not history_path.exists() and measured.read_bytes() == previous
    edit.restore_records(undo=False)
    assert tuple(output.read_bytes() for output in outputs) == saved


def test_result_rechecks_inputs_after_initial_settings_are_published(first_export_recipe):
    project, recipe, body = first_export_recipe
    path = export_preferences_path(project)
    result = result_path(project, "scan-scan")

    def change_recipe_before_result(_staged, target):
        if target == result:
            assert path.is_file()
            store_payload(recipe, RECIPE, {**body, "export": ["face:right"]})

    with track_publications(change_recipe_before_result):
        with pytest.raises(ValueError, match="selected.json changed"):
            run_survey(project, recipe_path=recipe)

    assert not path.exists() and not (project / PROJECT_UPDATE_DIR).exists()
    assert load_active_survey(project) is None
    run_survey(project, recipe_path=recipe)
    assert export_selection(load_active_survey(project)) == ("face:right",)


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
