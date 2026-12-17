"""Keep Measure notices readable without changing the recorded input evidence."""

from dataclasses import replace
from threading import Event

import pytest

from cloudet.data.face_acquisition import confirmed_acquisition_path, face_acquisition_path
from cloudet.data.formats import RECIPE, store_payload
from cloudet.data.object_storage import load_objects, objects_path
from cloudet.data.operations.operation_history import operation_history_path
from cloudet.data.survey.paths import result_path
from cloudet.gui.common import render_surface
from cloudet.gui.measure import face_details, object_operations
from cloudet.gui.measure.input_names import outdated_input_names
from cloudet.gui.project_selection import FaceKey
from cloudet.measure.find_faces import find_faces
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.register_testbed import open_window
from tests.support.survey_testbed import opposing_faces_project, photogrammetry_search_project, picked_project
from tests.support.window_actions import tree_command, wait_for_result


@pytest.fixture
def without_rendering(monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("3D unavailable")

    monkeypatch.setattr(render_surface, "create_render_view", unavailable)


@pytest.mark.parametrize(("change_faces", "change_recipe", "expected"), [
    (True, False, "face assignments"),
    (False, True, "objects.json"),
    (True, True, "objects.json, face assignments"),
], ids=["internal", "external", "both"])
def test_changed_face_assignments_and_the_same_named_external_recipe(tmp_path, change_faces, change_recipe, expected):
    project = tmp_path / "project"
    project.mkdir()
    picked_project(project)
    recipe = tmp_path / "objects.json"
    body = {"version": 2, "faces": {"front": {"face_id": "front"}},
            "construct": [{"id": "Offset", "op": "offset", "plane": "front", "distance_mm": 1.0}]}
    store_payload(recipe, RECIPE, body, root=tmp_path)
    run_survey(project, recipe_path=recipe)
    initial = load_active_survey(project)
    saved = result_path(project, initial.solution.identity)
    contents = saved.read_bytes()
    assert initial.is_current

    if change_faces:
        edit_objects(project, "assume face error", "front", 0.05)
    if change_recipe:
        body["construct"][0]["distance_mm"] = 2.0
        store_payload(recipe, RECIPE, body, root=tmp_path)

    record = load_active_survey(project)
    assert record.outdated_inputs == ("objects.json",)
    assert outdated_input_names(record) == expected
    assert saved.read_bytes() == contents


@pytest.mark.parametrize("change", ["confirmed", "both", "mixed"])
def test_find_input_names_keep_external_recipe_distinct(tmp_path, change):
    project = tmp_path / "project"
    project.mkdir()
    photogrammetry_search_project(project)
    found = find_faces(project, cancelled=lambda: False, progress=lambda *_: None)
    assert found.faces["top"].sources
    confirmed = confirmed_acquisition_path(project, found.solution, found.result_key)
    active = face_acquisition_path(project, found.solution)
    external = tmp_path / confirmed.name
    recipe = {"faces": {"top": {"face_id": "top"}},
              "construct": [{"id": "raised", "op": "offset", "plane": "top", "distance_mm": 1.}]}
    store_payload(external, RECIPE, recipe, root=tmp_path)
    saved = run_survey(project, recipe_path=external).saved
    contents = saved.read_bytes()
    assert load_active_survey(project).is_current

    confirmed.write_bytes(confirmed.read_bytes() + b"\n")
    if change != "confirmed":
        active.write_bytes(active.read_bytes() + b"\n")
    if change == "mixed":
        recipe["construct"][0]["distance_mm"] = 2.
        store_payload(external, RECIPE, recipe, root=tmp_path)
        edit_objects(project, "assume face error", "top", 0.05)

    record = load_active_survey(project)

    assert not record.is_current and confirmed.relative_to(project).as_posix() in record.outdated_paths
    assert (active.relative_to(project).as_posix() in record.outdated_paths) == (change != "confirmed")
    expected = f"{external.name}, Find results, face assignments" if change == "mixed" else "Find results"
    assert outdated_input_names(record) == expected
    assert saved.read_bytes() == contents
    unrelated = confirmed_acquisition_path("", "another-adjustment", found.result_key)
    assert outdated_input_names(replace(record, outdated_inputs=(unrelated.name,),
                                        outdated_paths=(unrelated.as_posix(),))) == unrelated.name


def test_stale_fit_is_labelled(tmp_path, qtbot, monkeypatch, without_rendering):
    """Show the changed input in the face card while the fit is being recalculated."""
    picked_project(tmp_path)
    run_survey(tmp_path)
    edit_objects(tmp_path, "assume face error", "front", 0.05)
    refit = face_details.refit_stale_survey
    allow_refit = Event()

    def controlled_refit(*args, **kwargs):
        assert allow_refit.wait(timeout=10)
        return refit(*args, **kwargs)

    monkeypatch.setattr(face_details, "refit_stale_survey", controlled_refit)
    with open_window(qtbot, tmp_path) as window:
        try:
            window.set_workspace("measure")
            page = window.measure_page
            face = FaceKey("front")
            wait_for_result(qtbot, lambda: page.browser.catalogue_index(face).isValid())
            page.browser.tree.setCurrentIndex(page.browser.catalogue_index(face))
            wait_for_result(qtbot, lambda: page.faces.record is not None)
            assert page.faces.card.warning.text() == "Inputs changed since this face was measured: face assignments"
        finally:
            allow_refit.set()
            wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)


@pytest.mark.parametrize(("command", "name", "message"), [
    ("Rename face…", "Panel", "Face renamed."),
    ("Rename face…", "left", "Face renamed."),
    ("Delete face", None, "Face deleted."),
], ids=["rename", "case-only rename", "delete"])
def test_measure_reports_the_face_operation(tmp_path, qtbot, monkeypatch, without_rendering, command, name, message):
    monkeypatch.setattr(object_operations, "ask_text", lambda *args: name)
    monkeypatch.setattr(object_operations, "confirm_delete_face", lambda *args: True)
    opposing_faces_project(tmp_path)
    run_survey(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        selection = FaceKey("left")
        wait_for_result(qtbot, lambda: page.browser.catalogue_index(selection).isValid())
        tree_command(page.browser.tree, page.browser.catalogue_index(selection), command)
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
        assert window.status_message(workspace="measure") == message
        names = {face.id: face.name for _, face in load_objects(tmp_path).faces()}
        assert names == ({"left": name, "right": "Right"} if name is not None else {"right": "Right"})


@pytest.mark.parametrize("name", ["Left", "  Left  "], ids=["unchanged", "surrounding whitespace"])
def test_unchanged_face_name_skips_save(tmp_path, qtbot, monkeypatch, without_rendering, name):
    monkeypatch.setattr(object_operations, "ask_text", lambda *args: name)
    opposing_faces_project(tmp_path)
    edit_objects(tmp_path, "rename face", "right", "Other")
    run_survey(tmp_path)
    solution = load_active_survey(tmp_path).solution.identity
    paths = (objects_path(tmp_path), operation_history_path(tmp_path), result_path(tmp_path, solution))

    def saved_files():
        return [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths]

    refit = object_operations.refit_after_edit
    refits = []

    def count_refit(*args):
        refits.append(args)
        return refit(*args)

    monkeypatch.setattr(object_operations, "refit_after_edit", count_refit)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        selection = FaceKey("left")
        wait_for_result(qtbot, lambda: page.browser.catalogue_index(selection).isValid() and page.faces.record is not None)
        before = saved_files()
        window.status("Ready for rename.", workspace="measure")
        tree_command(page.browser.tree, page.browser.catalogue_index(selection), "Rename face…")
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

        assert window.status_message(workspace="measure") == "Ready for rename."
        assert not refits
        assert saved_files() == before
