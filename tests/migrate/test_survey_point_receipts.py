"""Keep survey history portable without trusting mismatched point-file metadata."""

from shutil import copytree

import pytest

from cloudet.cli import main
from cloudet.data import object_storage
from cloudet.data.records import read_record, write_record
from cloudet.data.scans import load_scans
from cloudet.data.survey.build_commands import result_command
from cloudet.data.survey.editable_recipe import available_geometry
from cloudet.data.survey.paths import result_path
from cloudet.data.survey.point_inputs import POINT_CONTENT_RECEIPT, capture_point_files, point_files_version
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.gui.measure.stages import MeasureStage
from cloudet.gui.project_selection import ObjectKey
from cloudet.measure.history.rows import measure_timeline, preview_measure_action
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey, save_survey_build
from cloudet.migrate.project_formats import migrate_project
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.register_testbed import open_window
from tests.support.window_actions import wait_for_result
from tests.support.survey_testbed import opposing_faces_project


def _file_receipt(project, original, relative):
    points = capture_point_files(project, load_scans(project), set(original["placed_scans"]))
    return {**original, "scan_input_version": point_files_version(points, project=project if relative else None)}


@pytest.fixture(params=["file", "project-files"])
def older_project(tmp_path, monkeypatch, request):
    root = tmp_path / "original"
    root.mkdir()
    opposing_faces_project(root)
    current = object_storage.placed_point_inputs

    def record_file_metadata(project):
        values = current(project)
        entry, = values["survey_inputs"]
        replaced = _file_receipt(project, entry, request.param == "project-files")
        return {**values, "survey_inputs": [{**replaced, "scan_version_kind": request.param}]}

    with monkeypatch.context() as patch:
        patch.setattr(object_storage, "placed_point_inputs", record_file_metadata)
        edit_objects(root, "rename face", "left", "Wall", workspace="measure")
    run_survey(root)
    record = load_active_survey(root)
    choices = {row.identity: row for row in available_geometry(record, {})}
    save_survey_build(root, record, result_command("offset", "Limit", {"plane": choices["left"]}, {"distance_mm": 12.}))
    return root


def _preview_rows(root):
    history, rows = measure_timeline(root)
    return tuple(preview_measure_action(root, history.history_version, row.operation.identity) for row in rows)


def _file_bytes(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_copy_keeps_converted_versions(older_project, capsys):
    root = older_project
    original = _file_bytes(root)
    changed = migrate_project(root, dry_run=True)
    assert any(path.endswith("/operations.json") for path in changed)
    assert _file_bytes(root) == original

    assert main(["migrate", str(root)]) == 0, capsys.readouterr()
    states = _preview_rows(root)
    copies = _preview_rows(copytree(root, root.parent / "transferred"))

    assert len(states) == 2
    assert [state.record.body for state in states] == [state.record.body for state in copies]
    assert len(copies[-1].record.body["assembly"]["planes"]) == 2
    assert load_active_survey(root).is_current


def test_copied_receipt_needs_its_original(older_project, capsys):
    root = copytree(older_project, older_project.parent / "transferred")
    before = _file_bytes(root)

    with pytest.raises(ValueError, match="original location"):
        _preview_rows(root)
    assert main(["migrate", str(root)]) == 1

    assert "original location" in capsys.readouterr().err
    assert _file_bytes(root) == before


def test_converts_unlabelled_file_receipt(tmp_path):
    opposing_faces_project(tmp_path)
    run = run_survey(tmp_path)
    saved = result_path(tmp_path, run.measurement.solution.identity)
    document = read_record(saved, MEASURE_RESULTS)
    for entry in document["inputs"]:
        if "scan_input_version" in entry:
            entry.update(_file_receipt(tmp_path, entry, False))
            entry.pop("scan_version_kind")
    write_record(saved, MEASURE_RESULTS, document["body"], root=tmp_path, inputs=document["inputs"])

    migrate_project(tmp_path)

    result = load_active_survey(tmp_path)
    assert result.is_current and result.body == document["body"]
    assert next(entry["scan_version_kind"] for entry in result.inputs if "scan_input_version" in entry) == POINT_CONTENT_RECEIPT


def _open_build(window):
    window.set_workspace("measure")
    page = window.measure_page
    choice = page.browser.catalogue_index(ObjectKey("housing"))
    page.browser.tree.setCurrentIndex(choice)
    page.choose_stage(MeasureStage.BUILD)
    return page.timeline


@pytest.mark.rendering
def test_copied_history_offers_conversion(qtbot, older_project):
    root = copytree(older_project, older_project.parent / "transferred")
    with open_window(qtbot, root) as window:
        timeline = _open_build(window)
        wait_for_result(qtbot, lambda: len(timeline.rows) == 2)
        timeline.table.setCurrentIndex(timeline.model.index(0, 1))
        wait_for_result(qtbot, lambda: "original location" in window.status_message(workspace="measure"))
        assert timeline.preview is None


@pytest.mark.rendering
def test_copied_converted_history_replays(qtbot, older_project):
    migrate_project(older_project)
    root = copytree(older_project, older_project.parent / "transferred")
    with open_window(qtbot, root) as window:
        timeline = _open_build(window)
        wait_for_result(qtbot, lambda: len(timeline.rows) == 2)
        timeline.table.setCurrentIndex(timeline.model.index(0, 1))
        wait_for_result(qtbot, lambda: timeline.preview is not None)
        assert timeline.preview.record.body["faces"]["left"]["name"] == "Wall"
